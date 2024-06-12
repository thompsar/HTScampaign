import os

import numpy as np
import multiprocessing as mp
from scipy.ndimage import shift
from scipy.optimize import differential_evolution, least_squares, minimize, nnls
from scipy.linalg import toeplitz
from fnnls import fnnls

from src.fargofile import fargofile
from src.mvmfile import mvmfile
from src.gaussians import gaussians, nd_gaussians
from src.global_tools import variable_linker, propagate_linked


class lifetime():
    """Class for loading and processing lifetime .mvm files"""

    #removed below and returned lifetime to being a special case of an mvmfile
    # because __getattr__ was breaking mp.pool() due to pickling issues causing RecursionError
    # also commented out self.instance = mvmfile(path) below
    # NOTE: This means fargofile class will no longer work. Need to figure out a way to do multiple inheritance
    # or have a way to convert a fargo file to an mvm file
    # Better yet! Change mvmfile to be more file agnostic and have a way to load fargo files
    def __getattr__(self, name):
        # assume it is implemented by self.instance
        return self.instance.__getattribute__(name)

    def get_range(self, endpoints):
        return np.where(
            (self.abcissa >= endpoints[0]) & (self.abcissa <= endpoints[1])
        )[0]

    def __init__(self, path, **kwargs):
        """
        Parameters
        ----------
        path : str
            Path to lifetime mvm (fltpr) or csv (fargoland) file
        kwargs: {save: False}
            For saving results of fit to .npz (to be deprecated?)
        """
        # super().__init__(path)
        file_extension = os.path.splitext(path)[1]

        if file_extension == '.mvm':
            self.instance = mvmfile(path)
            # Units in ns
            self.data_ranges = {
                'ch1': {
                    'Data Range': [5, 30],
                    'Fit Range': [0, 50],
                    'Moment Offset': 12,
                },
                'ch2': {
                    'Data Range': [50, 80],
                    'Fit Range': [50, 100],
                    'Moment Offset': 61,
                },
            }

        elif file_extension == '.csv':
            self.instance = fargofile(path)
            self.data_ranges = {
                'ch1': {
                    'Data Range': [10, 50],
                    'Fit Range': [5, 55],
                    'Moment Offset': 12,
                },
                'ch2': {
                    'Data Range': [50, 80],
                    'Fit Range': [50, 100],
                    'Moment Offset': 61,
                },
            }
        else:
            raise ValueError('File type not supported')

        assert (self.type == 'Lifetime') | (
            self.type == 'IRF'
        ), 'mvm is not a lifetime/IRF file'
        self.__dict__.update(**kwargs)
        self.kwargs = kwargs

        # NOTE: fargoland files dont have a 2 channels but below holds true
        if self.type == 'IRF':
            self.primary_channel = (self.abcissa[self.ordinate[:, 0].argmax()] > 40) * 1
        else:
            self.primary_channel = 0

        # initialize primary metrics

        nwells = self.metadata['Nwells']
        self.nwells = nwells
        self.peak = np.zeros(nwells)
        self.intensity = np.zeros(nwells)
        self.moment = np.zeros(nwells)
        self.ratio = np.zeros(nwells)
        self.compute_metrics()

        self.time = self.abcissa[self.fit_range]
        npts = self.time.size
        self.npts = npts
        self.dt = np.median(np.diff(self.time))

        # components for convolution
        self.idxs = np.arange(npts)
        self.tri = np.zeros((npts, npts))
        self.ones_tri = np.zeros((npts, npts))
        for i in range(npts):
            np.fill_diagonal(self.tri[i:, :], self.idxs[i])

        self.ones_tri[np.tril_indices(npts)] = 1
        # default is 1 component fit
        self.flt_components = np.zeros((2, nwells))
        self.fret_components = np.zeros((3, nwells))
        self.qshifts = np.zeros(nwells)
        self.scatters = np.zeros(nwells)
        self.donly_fracs = np.zeros(nwells)
        self.waveform_fits = np.zeros((npts, nwells))
        self.bounds = None
        self.guess = None

    def compute_metrics(self):

        # If maximal value of first two columns is > 40ns and 2 channels,
        # primary channel is ch2 (idx 1).
        # Only care about the data in the primary channel.

        nchannels = self.metadata['nchannels']

        # Find the index position of the nearest points on x-axis to the
        # selected data ranges
        channel_ranges = [
            self.get_range(self.data_ranges[channel]['Data Range'])
            for channel in ['ch1', 'ch2']
        ]
        # +1 to make end inclusive in range
        # self.fit_range = np.arange(xindex[4], xindex[5]+1)
        fit_channel = 'ch' + str(self.primary_channel + 1)
        self.fit_range = self.get_range(self.data_ranges[fit_channel]['Fit Range'])

        # Store portion of ordinate we are interested in fitting,
        # rotate so one full waveform per row for iteration purposes
        # NOTE: should change ordinate so that it is already in this format
        self.waveforms = self.ordinate[
            self.fit_range, self.primary_channel :: nchannels
        ].T

        # Create mask corresponding to empty wells, which are NaNs
        self.mask = ~np.isnan(self.waveforms[:, 0])

        # Recall that in 2 channel data ordinate has 2 channels per well, so step over
        # secondary channel as needed with primary_channel::nchannels
        data_window = self.ordinate[
            channel_ranges[self.primary_channel], self.primary_channel :: nchannels
        ]
        self.peak = np.max(data_window, axis=0)
        self.intensity = np.sum(data_window, axis=0)
        self.moment = (
            np.dot(self.abcissa[channel_ranges[self.primary_channel]], data_window)
            / self.intensity
        )

        # if 2 channel calculate ratio
        if nchannels == 2:
            self.ratio = np.max(
                self.ordinate[channel_ranges[0], 0::2], axis=0
            ) / np.max(self.ordinate[channel_ranges[1], 1::2], axis=0)

            # invert if primary channel is ch2
            if self.primary_channel:
                self.ratio = 1 / self.ratio

        self.raw_moment = self.moment  # save for perfomring IRF corrected moment
        # correct moment for inherent offset (due to light path differences)
        self.moment = self.moment - self.data_ranges[fit_channel]['Moment Offset']

    def fit(
        self,
        irf,
        fit_type='flt',
        ncomponents=1,
        method='lm',
        qshift=True,
        scatter=False,
        donly=False,
        global_masks=[],
        variable_link=[],
    ):
        """Fits all waveforms to n(components) lifetime decays

        Parameters
        ----------
        irf : mvm oject or path string
            pre-loaded IRF MVMfile object OR path to IRF
        fit_type : str, optional
            'flt' (default) or 'fret-distance'
        ncomponents : int, optional
             number of exponentials to fit with, by default 1
        method : str, optional
            lm: (default) Levenberg-Marquardt, fast, dont fit scatter w/o fit_qshift
            differential-evolution: Robust, considerably slower
            minimize: alternative to lm, but slower
        qshift : bool, int, float, optional
            case bool
            Fits qshift otherwise defaults to 0 (original irf)
            case int | float
            Fractions of time bin width with which to fix q-shift to (from say DMSO fit)
            by defualt False
        scatter : bool, int, float, optional
            case bool
            Fits light scatter to waveform in form of (shifted) irf, by default False
            case int | float
            Adds fixed light scatter in range (0,1) # NOTE: Implement test for this!
            by defualt False
        donly : bool, int, float, optional
            case bool
            Fits donor only component to waveform
            case int | float
            Adds fixed donor only component in range (0,1)
            # NOTE: Implement test for this!
        global_mask: np.array (n, Nwells mask)
            Fit corresponding waveforms (according to matrix position) globally, can
            stack multiple different masks vertically to handle multiple combinations
        variable_link: np.array
            List of variables to link in global fit,
            e.g. ['r1', 'r2'] for distance fits (variables a, r, s)
                 ['t1', 't2'] for lifetime fits (variables a, t)

        Returns
        -------
        lifetime object with flt_components, waveform_fits, qshifts and
        scatters populated
        """

        # TODO: remove need for IRF, have pre-loading step
        # Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf, lifetime):
            irf = lifetime(irf)
        if np.all(irf.abcissa != self.abcissa):
            raise ValueError('IRF and Data abcissa do not match')

        # recompute metrics if irf shows need for channel flip
        if self.primary_channel != irf.primary_channel:
            self.primary_channel = irf.primary_channel
            self.compute_metrics()

        # TODO: remove IRF initialization from fit!!
        self.irf = np.mean(irf.ordinate, axis=1)
        self.irf = self.irf[self.fit_range]
        self.irf = self.irf / np.max(self.irf)

        self.variable_link = variable_link

        if len(variable_link) > 0:
            # Note, this should be moved proably and have error checking
            # for when global fitting isnot being done
            # and to make sure linked variables match everythig else
            # that is user chosen
            self.gaussian_func = nd_gaussians
        else:
            self.gaussian_func = gaussians

        if fit_type == 'flt':
            if isinstance(qshift, bool) or qshift == 0:
                # either no q-shift or it is later fit when qshift is bool
                self.shifted_irf = self.irf
            else:
                self.shifted_irf = shift(self.irf, qshift)

            if self.flt_components.shape[0] != ncomponents * 2:
                self.flt_components = np.zeros([ncomponents * 2, self.nwells])

            self.convolution_components = np.zeros((ncomponents, self.npts))

        elif fit_type == 'fret-distance':
            if self.fret_components.shape[0] != ncomponents * 3:
                self.fret_components = np.zeros([ncomponents * 3, self.nwells])

        else:
            raise ValueError('fit_type must be flt or fret-distance')

        if len(global_masks) > 0:
            # enforce dims of n,Nwells
            if global_masks.ndim == 1:
                global_masks = global_masks[None, :]

            unified_masks = [np.logical_and(mask, self.mask) for mask in global_masks]
            # list of ndarrays of normalized waveforms to be globally fit
            self.waveform_sets = [
                self.waveforms[mask, :] / self.peak[mask][:, None]
                for mask in unified_masks
            ]

            self.well_idxs = [
                (mask * np.arange(self.nwells))[mask] for mask in unified_masks
            ]

        else:
            self.waveform_sets = self.waveforms[self.mask, :]
            # Normalize waveform peak intensity to 1
            self.waveform_sets = self.waveform_sets / self.peak[self.mask][:, None]

            self.well_idxs = self.mask * np.arange(self.nwells)
            self.well_idxs = self.well_idxs[self.mask]

        for well_idx, waveform in zip(self.well_idxs, self.waveform_sets):
            if waveform.ndim > 1:
                self.nwaveforms = waveform.shape[0]
            else:
                self.nwaveforms = 1

            if len(self.variable_link) > 0:

                self.variable_link_mask = variable_linker(
                    self.nwaveforms, ncomponents, variable_link, fit_type=fit_type
                )

            fit_elements = self.build_fit_func(
                fit_type, ncomponents, method, qshift, scatter, donly, waveform
            )
            fit_func, bounds, guess, param_loc = fit_elements
            if self.bounds is not None:
                # Check dimensionality of bounds vs self.bounds
                if np.array(bounds).shape != np.array(self.bounds).shape:
                    raise ValueError(
                        'Bounds are incorrect dimensionality for selected metrics, must be '
                        + str(np.array(bounds).shape)
                    )
                else:
                    bounds = self.bounds
                    if self.guess is None:
                        guess = np.mean(bounds, axis=1).tolist()
            if self.guess is not None:
                # Check dimensionality of guess vs self.guess
                if np.array(guess).shape != np.array(self.guess).shape:
                    raise ValueError(
                        'Guess is incorrect dimensionality for selected metrics, must be '
                        + str(np.array(guess).shape)
                    )
                else:
                    guess = self.guess

            if method == 'differential-evolution':
                # warnings.simplefilter("error", OptimizeWarning)
                fitresult = differential_evolution(
                    fit_func, bounds=bounds, x0=guess, polish=True
                )['x']
            elif method == 'lm':
                # need to ensure positive with lm, hence abs
                fitresult = np.abs(least_squares(fit_func, x0=guess, method='lm').x)
            elif method == 'minimize':
                min_result = minimize(fit_func, x0=guess, bounds=bounds)
                fitresult = min_result.x
                self.min_result = min_result
            else:
                raise ValueError('Method \'' + method + '\' not recognized')

            if fit_type == 'flt':
                fit_components = self.flt_components
                fit_dims = 2
                param = qshift
                param_storage = self.qshifts
            elif fit_type == 'fret-distance':
                fit_components = self.fret_components
                fit_dims = 3
                param = donly
                param_storage = self.donly_fracs
            else:
                raise ValueError('fit_type must be flt or fret-distance')

            # NOTE: value and runtime errors are there to catch when doing
            # global analysis (or single waveform) and well_idx is an array
            # of waveforms to fit globally.
            # Better to code this explicitly as if else instead of try except?
            try:

                fit_components[:, well_idx] = np.abs(
                    fitresult[: ncomponents * fit_dims]
                )
            except (ValueError, RuntimeError):
                if len(self.variable_link) > 0:

                    coeff_matrix = propagate_linked(fitresult, self.variable_link_mask)
                    fit_components[:, well_idx] = np.abs(coeff_matrix).T

                else:
                    fit_components[:, well_idx] = np.abs(
                        fitresult[: ncomponents * fit_dims]
                    )[:, None]

            if isinstance(param, bool):
                if param:
                    param_storage[well_idx] = fitresult[param_loc]
                else:
                    param_storage[well_idx] = 0
            else:
                param_storage[well_idx] = param

            if isinstance(scatter, bool):
                if scatter:
                    self.scatters[well_idx] = fitresult[-1]
                else:
                    self.scatters[well_idx] = 0
            else:
                self.scatters[well_idx] = scatter

            if isinstance(well_idx, (list, np.ndarray)):
                for well in well_idx:
                    self.waveform_fits[:, well] = self.well_sim(well, fit_type)
            else:
                self.waveform_fits[:, well_idx] = self.well_sim(well_idx, fit_type)

        if fit_type == 'flt':
            amps = self.flt_components[:ncomponents, :]
            taus = self.flt_components[ncomponents:, :]
            # Compute intensity weighted average lifetime
            with np.errstate(divide='ignore', invalid='ignore'):
                self.lifetime = np.sum(amps * taus**2, axis=0) / np.sum(
                    amps * taus, axis=0
                )

            # Moment Adjustment
            # Subtract the moment of the irf from the raw moment
            self.moment = self.raw_moment - np.median(irf.raw_moment)

        # NOTE need for transpose in waveforms below
        # change data loading so its always 1 waveform per row?
        if self.kwargs.get('save', False):
            np.savez(
                os.path.join(
                    'data',
                    'processed',
                    os.path.basename(self.path).split('.')[0] + '.npz',
                ),
                x=self.time,
                y=self.waveforms.T,
                fit=self.waveform_fits,
            )

        return self

    def fit_tikhonov(
        self,
        alpha=1,
        method='fnnls',
        global_masks=[],
    ):
        """ """
        if len(global_masks) > 0:
            # enforce dims of n,Nwells
            if global_masks.ndim == 1:
                global_masks = global_masks[None, :]

            unified_masks = [np.logical_and(mask, self.mask) for mask in global_masks]
            # list of ndarrays of normalized waveforms to be globally fit
            self.waveform_sets = [
                self.waveforms[mask, :] / self.peak[mask][:, None]
                for mask in unified_masks
            ]

            self.well_idxs = [
                (mask * np.arange(self.nwells))[mask] for mask in unified_masks
            ]

        else:
            self.waveform_sets = self.waveforms[self.mask, :]
            # Normalize waveform peak intensity to 1
            self.waveform_sets = self.waveform_sets / self.peak[self.mask][:, None]

            self.well_idxs = self.mask * np.arange(self.nwells)
            self.well_idxs = self.well_idxs[self.mask]

        for well_idx, waveform in zip(self.well_idxs, self.waveform_sets):
            if waveform.ndim > 1:
                self.nwaveforms = waveform.shape[0]
            else:
                self.nwaveforms = 1

            fitresult = self.tikhonov(waveform, alpha=alpha, method=method)
            # NOTE: value and runtime errors are there to catch when doing
            # global analysis (or single waveform) and well_idx is an array
            # of waveforms to fit globally.
            # Better to code this explicitly as if else instead of try except?
            try:
                self.tik_distribs[:, well_idx] = fitresult

            except (ValueError, RuntimeError):

                self.tik_distribs[:, well_idx] = fitresult[:, None]

            if isinstance(well_idx, (list, np.ndarray)):
                for well in well_idx:
                    self.waveform_fits[:, well] = self.well_sim(
                        well, fit_type='tikhonov'
                    )
            else:
                self.waveform_fits[:, well_idx] = self.well_sim(
                    well_idx, fit_type='tikhonov'
                )

        return self

    def convolve(self, lifetime_coeff):
        """Application of the Trapezoid approximation for convolution of directly
        measured IRF
        Adapted from Talbot et al. J. Fluoresc (2015) 25:1169-1182 Equation 10a
        https://link.springer.com/article/10.1007/s10895-015-1583-4

        Attempts to compute equation 10(a) from above article by first
        separating out exponential term and computing cumsum (very fast). This may fail
        though due to overflow, usually at np.exp(1.e03). When it fails, must keep
        exponential term together and more exaustively compute the summation using
        self.tri for collecting appropriate components.

        Extrememly short lifetimes may also cause overflow in c1IRF and c2IRF,
        usually due to distance kernel having unrealizitically short distances.
        Adjust kernel boundaries and try again.
        NOTE: add proper exception handling to screen for this!

        Parameters
        ----------
        lifetime_coeff : 1d np.array
            array must be in form of amps, taus

        Returns
        -------
        np.array
            convolution of IRF and n-exponential decays
        """
        try:
            ncomponents = lifetime_coeff.size // 2
        except AttributeError:
            lifetime_coeff = np.array(lifetime_coeff)
            ncomponents = lifetime_coeff.size // 2
        # TODO: This is a temporary fix to handle when jumping between multiple
        # component fits might be able to eliminate by getting rid of need to split
        # up components by shrinking window where convolution occurs
        if self.convolution_components.shape[0] != ncomponents:
            self.convolution_components = np.zeros((ncomponents, self.npts))
        # take abs to ensure no negative components in fit routines without bounds (lm)
        amps, taus = np.abs(lifetime_coeff.reshape(2, -1))

        c1IRF = (taus * (taus / self.dt * (np.exp(self.dt / taus) - 1) - 1))[
            :, None
        ] * self.shifted_irf
        c2IRF = (
            taus
            * (np.exp(self.dt / taus) - taus / self.dt * (np.exp(self.dt / taus) - 1))
        )[:, None] * np.concatenate((self.shifted_irf[1:], self.shifted_irf[:1]))
        IRF = (c1IRF + c2IRF) / 2

        exponent = self.time / taus[:, None]
        # breaking it into a for loop costs a few microseconds (~4) when operiating
        # with the fast method on 2 components but allows the fast method to be used
        # when mixing very short lifetimes with long ones (the very short ones
        # use the triangle method)
        for idx, tau in enumerate(taus):
            with np.errstate(over='raise'):
                try:
                    self.convolution_components[idx] = np.exp(
                        -exponent[idx]
                    ) * np.cumsum(np.exp(exponent[idx]) * IRF[idx])

                except FloatingPointError:
                    self.convolution_components[idx] = np.sum(
                        IRF[idx] * np.exp(-self.tri * self.dt / tau) * self.ones_tri,
                        axis=1,
                    )
        convolution = np.dot(amps, self.convolution_components)
        return convolution

    def build_fit_func(
        self, fit_type, ncomponents, method, qshift, scatter, donly, waveform
    ):

        # Decorator factories for applying qshift, scatter and compute error of fit
        def compute_error_func(method):
            def decorator(fit_func):
                def wrapper(fit_coeff):
                    fit = fit_func(fit_coeff)
                    residual = fit - waveform
                    if method == 'lm':
                        if residual.ndim > 1:
                            return residual.flatten()
                        else:
                            return residual
                    elif method == 'testing':
                        return fit
                    else:
                        return np.sum(residual**2)

                return wrapper

            return decorator

        def fit_scatter(scatter):
            def decorator(fit_func):
                if isinstance(scatter, bool):
                    if scatter:

                        def wrapper(fit_coeff):
                            # NOTE: Transpose below was to handle dimensionality mismatch
                            # when doing linked parameters.
                            # Check parameter linking dimensions
                            return (
                                fit_func(fit_coeff).T + fit_coeff[-1] * self.shifted_irf
                            )

                    # Otherwise do nothing
                    else:

                        def wrapper(fit_coeff):
                            return fit_func(fit_coeff)

                # Otherwise add fixed (numeric) scatter
                else:

                    def wrapper(fit_coeff):
                        return fit_func(fit_coeff) + scatter * self.shifted_irf

                return wrapper

            return decorator

        def fit_qshift(qshift):
            def decorator(fit_func):
                if isinstance(qshift, bool) and qshift:

                    def wrapper(fit_coeff):
                        self.shifted_irf = shift(self.irf, fit_coeff[qshift_loc])
                        # self.shifted_irf = self.shifted_irf/self.shifted_irf.max()
                        return fit_func(fit_coeff)

                else:
                    # Otherwise do nothing,
                    # q-shift already applied in head of self.fit()
                    def wrapper(fit_coeff):
                        return fit_func(fit_coeff)

                return wrapper

            return decorator

        def convolution(fit_coeff):
            # TODO: This is not configured for linked-variable global analysis!!
            # remake in style of kernel_projection below
            lifetime_coeff = fit_coeff[: ncomponents * 2]
            return self.convolve(lifetime_coeff)

        def fit_donly(donly):
            def decorator(fit_func):
                if isinstance(donly, bool):
                    if donly:

                        def wrapper(fit_coeff):
                            return (1 - fit_coeff[donly_loc][:, None]) * fit_func(
                                fit_coeff
                            ) + fit_coeff[donly_loc][:, None] * self.donly_sim

                    # Otherwise do nothing
                    else:

                        def wrapper(fit_coeff):
                            return fit_func(fit_coeff)

                # Otherwise add fixed (numeric) donly
                else:

                    def wrapper(fit_coeff):
                        return (1 - donly) * fit_func(
                            fit_coeff
                        ) + donly * self.donly_sim

                return wrapper

            return decorator

        def kernel_projection(fit_coeff):

            if len(self.variable_link) > 0:
                coeff_matrix = propagate_linked(fit_coeff, self.variable_link_mask)
                amps = coeff_matrix[:, :ncomponents]
                centers = coeff_matrix[:, ncomponents : 2 * ncomponents]
                sigs = coeff_matrix[:, 2 * ncomponents :]

            else:
                amps, centers, sigs = fit_coeff[: ncomponents * 3].reshape(3, -1)

            distribution = self.gaussian_func(self.r, amps, centers, sigs)
            projection = np.dot(self.kernel, distribution)

            # have validated the above code, but multiple component
            # gaussians seem to need rotation to get waveforms into the rows

            if projection.ndim > 1:
                return projection.T
            return projection

        if fit_type == 'flt':
            # Amps, Taus
            flt_bounds = [[0, 2]] * ncomponents + [[0.5, 6]] * ncomponents
            # NOTE: initial conditions cruicial for LM algorithm
            flt_guess = [1 / ncomponents] * ncomponents + [2.0] * ncomponents
            qshift_loc = None

            if isinstance(qshift, bool) and qshift:
                if isinstance(scatter, bool) and scatter:
                    qshift_loc = -2
                    flt_bounds = flt_bounds + [[0, 4]] + [[0, 2]]
                    flt_guess = flt_guess + [0.87] + [0.01]
                else:
                    qshift_loc = -1
                    flt_bounds = flt_bounds + [[0, 4]]
                    flt_guess = flt_guess + [0.87]
            elif isinstance(scatter, bool) and scatter:
                flt_bounds = flt_bounds + [[0, 2]]
                flt_guess = flt_guess + [0.01]

            @compute_error_func(method)
            @fit_scatter(scatter)
            @fit_qshift(qshift)
            def fit_func(fit_coeff):
                return convolution(fit_coeff)

            return fit_func, flt_bounds, flt_guess, qshift_loc

        elif fit_type == 'fret-distance':
            # Amps, Centers, Sigs

            fret_bounds = (
                [[0, 2]] * ncomponents
                + [[2, 10]] * ncomponents
                + [[np.diff(self.r)[0], 5 / 2.355]] * ncomponents
            )

            if len(self.variable_link) > 0:
                fret_bounds = np.array(fret_bounds * self.nwaveforms)[
                    self.variable_link_mask.flatten()
                ].tolist()

            fret_guess = np.mean(fret_bounds, axis=1).tolist()
            donly_loc = None

            if isinstance(donly, bool) and donly:
                if isinstance(scatter, bool) and scatter:
                    # donly_loc = -2
                    donly_loc = np.arange(-self.nwaveforms, 0) - 1
                    fret_bounds = fret_bounds + [[0, 2]] * self.nwaveforms + [[0, 1]]
                    fret_guess = fret_guess + [0.5] * self.nwaveforms + [0.01]
                else:
                    # donly_loc = -1
                    donly_loc = np.arange(-self.nwaveforms, 0)
                    fret_bounds = fret_bounds + [[0, 2]] * self.nwaveforms
                    fret_guess = fret_guess + [0.5] * self.nwaveforms
            elif isinstance(scatter, bool) and scatter:
                fret_bounds = fret_bounds + [[0, 1]]
                fret_guess = fret_guess + [0.01]

            @compute_error_func(method)
            @fit_scatter(scatter)
            @fit_donly(donly)
            def fit_func(fit_coeff):
                return kernel_projection(fit_coeff)

            return fit_func, fret_bounds, fret_guess, donly_loc

    def well_sim(self, well_idx, fit_type='flt'):
        """Simulates waveform of given well once fit

        Parameters
        ----------
        fit_type : str
            Type of fit to be simulated (flt or fret-distance)
        well_idx : int
            ID of well to be simulated (zero index)
            i.e. 1536 well plate has wells from 0-1535

        Returns
        -------
        np.array
            Simulated waveform of well
        """

        self.shifted_irf = shift(self.irf, self.qshifts[well_idx])

        if fit_type == 'flt':
            convolution = self.convolve(self.flt_components[:, well_idx])
            convolution = convolution + self.scatters[well_idx] * self.shifted_irf

            return convolution * self.peak[well_idx]

        elif fit_type == 'fret-distance':
            amps, centers, sigs = np.abs(
                self.fret_components[:, well_idx].reshape(3, -1)
            )

            distribution = gaussians(self.r, amps, centers, sigs)
            projection = np.dot(self.kernel, distribution)
            # TODO: donly_sim gets created at build_kernel time, but this may not be
            # the case if the kernel is not being genrated and just want to simulate
            # a fit, so: need to also save those parameters when building the kernel,
            # and therefore need to have the kernel pass this info to the
            # appropriate well. ie. kernel also needs to have mask passed to it!
            projection = (
                1 - self.donly_fracs[well_idx]
            ) * projection + self.donly_fracs[well_idx] * self.donly_sim
            projection = projection + self.scatters[well_idx] * self.shifted_irf

            return projection * self.peak[well_idx]

        elif fit_type == 'tikhonov':
            # if self.tik_distribs.shape[0] > self.dimensions:
            #     kernel = np.hstack((self.kernel, self.donly_sim[:, None]))
            # else:
            #     kernel = self.kernel
            return np.dot(self.kernel, self.tik_distribs[:, well_idx]) * self.peak[well_idx]

    def init_kernel(self, r0=4.9, dimensions=512, constrained=True):
        self.r0 = r0
        self.dimensions = dimensions
        if constrained:
            self.rmin = 0.5 * r0
            self.rmax = 2 * r0
        else:
            self.rmin = 0.3 * r0
            self.rmax = 4 * r0

        # distance axis in nm
        self.r = np.linspace(self.rmin, self.rmax, self.dimensions)
        self.donly_fracs = np.zeros(self.nwells)
        self.tik_distribs = np.zeros((self.dimensions, self.nwells))
        self.alphas = np.logspace(-4, 4, 80)

    def build_kernel(
        self, flt_components, qshift=0, tau_rad=None, weighting='radiative'
    ):

        try:
            # NOTE: Need to add some sort of catch for if init_kernel
            # hasnt been run yet (i.e. run it here)

            try:
                ncomponents = flt_components.size // 2
            except AttributeError:
                flt_components = np.array(flt_components)
                ncomponents = flt_components.size // 2

            self.convolution_components = np.zeros((ncomponents, self.npts))

            self.shifted_irf = shift(self.irf, qshift)
            # self.shifted_irf = self.shifted_irf/self.shifted_irf.max()
            self.donly_sim = self.convolve(flt_components)
            self.donly_sim = self.donly_sim / self.donly_sim.max()

            self.kernel = np.zeros((self.npts, self.dimensions))  # time vs distance

            amps, taus = np.abs(flt_components.reshape(2, -1))
            if weighting == 'amplitude':
                # amplitude weighted average for computing scaled R0
                # See Agafonov et al 2009 supplementary info for partial derivation
                tau_avg = np.sum(amps * taus) / np.sum(amps)
            elif weighting == 'intensity':
                # intensity weighted average for computing scaled R0
                # Not able to find this in use anywhere, but provides results similar
                # to radiative weighted average
                tau_avg = np.sum(amps * taus**2) / np.sum(amps * taus)
            elif weighting == 'radiative':
                # radiative lifetime weighted average for computing scaled R0
                # radiative lifetime for donor can be determined from
                # quantum yeild and lifetime
                # so for Alexa 488 QY = 0.92 and lifetime is 4.1 ns
                # therefore tau_rad = 4.1 ns / 0.92 = 4.456 ns
                if tau_rad is None:
                    raise ValueError(
                        'Must provide radiative lifetime (tau_rad keyword) for weighting'
                    )
                tau_avg = tau_rad
            else:
                tau_avg = taus

            # R0i = R0*(τi/τavg)^(1/6)
            self.r0s = self.r0 * (taus / tau_avg) ** (1 / 6)

            nd_coeff = np.repeat(flt_components[None, :], self.dimensions, 0)

            frets = 1 / (1 + (self.r0s / self.r[:, None]) ** 6)
            # modify lifetimes with fret components, i.e. calculate tau -> tau fret
            tau_fret = nd_coeff[:, ncomponents : ncomponents * 2] * frets
            nd_coeff[:, ncomponents : ncomponents * 2] = tau_fret

            for idx, coeff in enumerate(nd_coeff):
                self.kernel[:, idx] = self.convolve(coeff)
                self.kernel[:, idx] = self.kernel[:, idx] / (self.kernel[:, idx].max())

        except Exception as e:

            raise e

    def build_Lmatrix(self, type='second-derivative', donly=False):
        """Builds the L matrix for the tikhonov regularization

        Parameters
        ----------
        type : str, optional
            Type of tihonov matrix to be used, by default 'second-derivative'
            'identity' : Identity matrix, no additional penalty beyond alpha
            'first-defivative' : Penalize steep slopes
            'second-derivative' : Penalize rapid turns

        Returns
        -------
        np.array
            L matrix for Tikhonov regularization
        """
        #NOTE: modifying the kernel here for donly is not ideal, as it messes up other fits 
        # that may be done with the kernel. Need to find a way to do this without modifying the kernel such as creating a second?
    
        first_column = np.zeros(self.dimensions)
        first_row = np.zeros(self.dimensions)
        if type == 'second-derivative':
            first_column[0] = 1
            first_row[:3] = [1, -2, 1]
            Lmatrix = toeplitz(first_column, first_row)
            self.Lmatrix = Lmatrix[: self.dimensions - 2, :]
        elif type == 'first-derivative':
            first_column[0] = -1
            first_row[:2] = [-1, 1]
            Lmatrix = toeplitz(first_column, first_row)
            self.Lmatrix = Lmatrix[: self.dimensions - 1, :]
        elif type == 'identity':
            self.Lmatrix = np.eye(self.dimensions)
        else:
            raise ValueError(
                'type must be second-derivative, first-derivative or identity'
            )
        if donly:
            zeros = np.zeros(self.Lmatrix.shape[0])
            self.Lmatrix = np.hstack((self.Lmatrix, zeros[:, None]))
            Lmatrix[-1, :] = 0
            self.kernel = np.hstack((self.kernel, self.donly_sim[:, None]))
            self.tik_distribs = np.zeros((self.dimensions + 1, self.nwells))

    def tikhonov(self, waveform, alpha=1, method='fnnls'):
        """Performs Tikhonov regularization
        Minimizes the following cost function:
        ||Ax - b||^2 + alpha*||L*x||^2
        Where A is the kernel, x is the fit coefficients, b is the waveform(s)
        Minimization via nnls is handled for each term by stacking them vertically and equating
        alpha*L*x to a zero vector

        Parameters
        ----------
        alpha : float, optional
            Regularization parameter, by default 1
        global_masks : np.array, optional
            Mask for global fitting, by default []

        Returns
        -------
        np.array
            Regularized kernel
        """

        if method == 'nnls':
            solver = nnls
        elif method == 'fnnls':
            solver = fnnls
        else:
            raise ValueError('method must be nnls or fnnls')

        if self.nwaveforms == 1:
            Amat = np.concatenate([self.kernel, alpha * self.Lmatrix])
            # Note: flatten is needed below because passing a single waveform in with global_mask wraps it in an extra dimension
            # see you other bug notes on checking ndim of waveform
            bvec = np.concatenate([waveform.flatten(), np.zeros(self.Lmatrix.shape[0])])
            return solver(Amat, bvec)[0]
        else:
            Amats = np.concatenate(
                [np.tile(self.kernel, (self.nwaveforms, 1)), alpha * self.Lmatrix]
            )
            bvec = np.concatenate([waveform.flatten(), np.zeros(self.Lmatrix.shape[0])])
            return solver(Amats, bvec)[0]

    def build_lcurve(self, waveform, method='fnnls'):
        """Builds the L-curve for the Tikhonov regularization

        Parameters
        ----------
        well_idx : int
            ID of well used (zero index)
            i.e. 1536 well plate has wells from 0-1535
        method : str, optional
            Solver for Tikhonov regularization, by default 'fnnls'

        Returns
        -------
        np.array
            x, y coordinates of the L-curve
        """

        pool = mp.Pool()
        results = [
            pool.apply_async(
                self.tikhonov,
                args=(waveform,),
                kwds={'alpha': alpha, 'method': method},
            )
            for alpha in self.alphas
        ]
        self.lcurve_distances = np.array([p.get() for p in results])
        pool.close()
        self.lcurve_fits = np.dot(self.kernel,self.lcurve_distances.T).T

        self.residualnorm = np.linalg.norm((self.lcurve_fits - waveform), axis=1)**2
        self.solutionnorm = np.linalg.norm(np.dot(self.Lmatrix,self.lcurve_distances.T).T,axis=1)**2