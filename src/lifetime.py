import os
import numpy as np
from scipy.optimize import minimize, differential_evolution, least_squares
from scipy.ndimage import shift
from src.mvmfile import mvmfile


class lifetime(mvmfile):
    """Class for loading and processing lifetime .mvm files
    """

    def __init__(self, path, params=None, **kwargs):
        """
        Parameters
        ----------
        path : str
            Path to lifetime mvm file
        params : np.array, optional
            Customize fit parameters, see structure below, by default None
        kwargs: {save: False}
            For saving results of fit to .npz (to be deprecated?)
        """
        # process lifetime MVMfile using MVMFile class
        super().__init__(path)
        assert (self.type == 'Lifetime') | (self.type ==
                                            'IRF'), 'mvm is not a lifetime/IRF file'
        self.__dict__.update(**kwargs)
        self.kwargs = kwargs

        if params is None:
            params = np.zeros(8)
            params[0] = 5  # Ch1 Low: Time (ns)
            params[1] = 30  # Ch1 High: Time (ns)
            params[2] = 50  # Ch2 Low: Time (ns)
            params[3] = 80  # Ch2 High: Time (ns)
            params[4] = 0  # Lifetime Fit Low: Time (ns)
            params[5] = 50  # Lifetime Fit High: Time (ns)
            params[6] = 12  # Ch1 Offset
            params[7] = 61  # Ch2 Offset

        self.params = params
        if self.type == 'IRF':
            self.primary_channel = (
                self.abcissa[self.ordinate[:, 0].argmax()] > 40) * 1
        else:
            self.primary_channel = 0

        # initialize primary metrics
        self.peak = np.zeros(self.metadata['Nwells'])
        self.intensity = np.zeros(self.metadata['Nwells'])
        self.moment = np.zeros(self.metadata['Nwells'])
        self.ratio = np.zeros(self.metadata['Nwells'])
        self.compute_metrics()

        self.time = self.abcissa[self.fit_range]
        self.npts = self.time.size
        self.dt = np.median(np.diff(self.time))

        # components for convolution
        self.idxs = np.arange(self.npts)
        self.tri = np.zeros((self.npts, self.npts))
        self.ones_tri = np.zeros((self.npts, self.npts))
        for i in range(self.npts):
            np.fill_diagonal(self.tri[i:, :], self.idxs[i])

        self.ones_tri[np.tril_indices(self.npts)] = 1
        # default is 1 component fit
        self.flt_components = np.zeros((2, self.metadata['Nwells']))
        self.qshifts = np.zeros(self.metadata['Nwells'])
        self.scatters = np.zeros(self.metadata['Nwells'])
        self.flt_fit = np.zeros((self.npts, self.metadata['Nwells']))

    def compute_metrics(self):

        # If maximal value of first two columns is > 40ns and 2 channels,
        # primary channel is ch2 (idx 1). Only care about the data in the primary channel.
        #
        nchannels = self.metadata['nchannels']

        if self.primary_channel:
            self.params[4] = 50  # Lifetime Fit Low: Time (ns)
            self.params[5] = 100  # Lifetime Fit High: Time (ns)

        # Find the index position of the nearest points on x-axis to the selected params
        xindex = np.abs(np.floor(self.abcissa) -
                        self.params[:, np.newaxis]).argmin(axis=1)
        channel_ranges = [np.arange(xindex[0], xindex[1]+1),  # ch1,
                          np.arange(xindex[2], xindex[3]+1)]  # ch2
        # +1 to make end inclusive in range
        self.fit_range = np.arange(xindex[4], xindex[5]+1)
        self.channel_ranges = channel_ranges

        # Recall that in 2 channel data ordinate has 2 channels per well, so step over
        # secondary channel as needed with primary_channel::nchannels
        data_window = self.ordinate[channel_ranges[self.primary_channel],
                                    self.primary_channel::nchannels]
        self.peak = np.max(data_window, axis=0)
        self.intensity = np.sum(data_window, axis=0)
        self.moment = np.dot(self.abcissa[channel_ranges[self.primary_channel]],
                             data_window) / np.sum(data_window, axis=0)

        # if 2 channel calculate ratio
        if(nchannels == 2):
            self.ratio = np.max(self.ordinate[channel_ranges[0], 0::2], axis=0) /\
                np.max(self.ordinate[channel_ranges[1], 1::2], axis=0)

            # invert if primary channel is ch2
            if self.primary_channel:
                self.ratio = 1/self.ratio

        self.raw_moment = self.moment  # save for perfomring IRF corrected moment
        # correct moment for inherent offset
        self.moment = self.moment - \
            self.params[6+self.primary_channel:, np.newaxis]

    def fit(self, irf, ncomponents=1, method='lm', qshift=False, scatter=False, global_masks=[]):
        """Fits all waveforms to n(components) lifetime decays

        Parameters
        ----------
        irf : mvm oject or path string
            pre-loaded IRF MVMfile object OR path to IRF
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
            Adds light scatter to waveform in form of (shifted) irf, by default False
            case int | float
            Adds fixed light scatter in range (0,1) # NOTE: Implement test for this!
            by defualt False
        global_mask: np.array (n, Nwells)
            Fit corresponding waveforms (according to matrix position) globally, can stack
            multiple different masks vertically to handle multiple combinations

        Returns
        -------
        lifetime object with flt_components, flt_fits, qshifts and scatters populated
        """

        # Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf, lifetime):
            irf = lifetime(irf)
        if np.all(irf.abcissa != self.abcissa):
            raise ValueError('IRF and Data abcissa dont match')

        # recompute metrics if irf shows need for channel flip
        if self.primary_channel != irf.primary_channel:
            self.primary_channel = irf.primary_channel
            self.compute_metrics()

        self.irf = np.mean(irf.ordinate, axis=1)
        self.irf = self.irf[self.fit_range]
        self.irf = self.irf/np.max(self.irf)

        if type(qshift) in (float, int, np.float64, np.int64):
            self.shifted_irf = shift(self.irf, qshift)
        else:
            # either no q-shift or it is later fit when qshift is bool
            self.shifted_irf = self.irf

        if self.flt_components.shape[0] != ncomponents*2:
            self.flt_components = np.zeros(
                [ncomponents*2, self.metadata['Nwells']])

        self.convolution_components = np.zeros((ncomponents, self.npts))

        # Only fit waveforms in the primary channel, rotate so one full waveform per row
        self.waveforms = self.ordinate[self.fit_range,
                                       self.primary_channel::self.metadata['nchannels']].T

        self.mask = ~np.isnan(self.waveforms[:, 0])
        if len(global_masks) > 0:
            # enforce dims of n,Nwells
            if global_masks.ndim == 1:
                global_masks = global_masks[None, :]

            self.waveform_sets = [self.waveforms[np.logical_and(mask, self.mask), :] /
                                  self.peak[np.logical_and(mask, self.mask)][:, None]
                                  for mask in global_masks]

            self.well_idxs = [(np.logical_and(mask, self.mask) *
                              np.arange(self.metadata['Nwells']))[np.logical_and(mask, self.mask)]
                              for mask in global_masks]

        else:
            self.waveform_sets = self.waveforms[self.mask, :]
            # Normalize waveform peak intensity to 1
            self.waveform_sets = self.waveform_sets/self.peak[self.mask][:, None]

            self.well_idxs = self.mask*np.arange(self.metadata['Nwells'])
            self.well_idxs = self.well_idxs[self.mask]

        for well_idx, waveform in zip(self.well_idxs, self.waveform_sets):
            # Check to see if there is any signal
            # If signal is too low, results in lifetime/delta lifetime of NaN
            # Whether or not these should not be fit (they can be), should be deterimined
            # likely a problem well, though, so NAN serves as a good way to flag these.

            # # was 10, let it some bad scans
            # if (peak < 15) | np.isnan(peak):
            #     continue

            fit_elements = self.build_fit_func(ncomponents, method,
                                               qshift, scatter,
                                               waveform)
            fit_func, flt_bounds, flt_guess, qshift_loc = fit_elements

            if method == 'differential-evolution':
                # warnings.simplefilter("error", OptimizeWarning)
                fitresult = differential_evolution(
                    fit_func, flt_bounds)['x']
            elif method == 'lm':
                fitresult = np.abs(least_squares(
                    fit_func, x0=flt_guess, method='lm').x)
            elif method == 'minimize':
                fitresult = minimize(
                    fit_func, x0=flt_guess, bounds=flt_bounds).x
            else:
                raise ValueError('Method \''+method+'\' not recognized')

            # [amps...,taus...], ensure positive
            # NOTE: value and runtime errors are there to catch when doing global analysis and 
            # well_idx is an array of waveforms to fit globally. Better to code this explicitly
            # as if else instead of try except?
            try:
                self.flt_components[:, well_idx] = np.abs(fitresult[:ncomponents*2])
            except (ValueError, RuntimeError):
                self.flt_components[:, well_idx] = np.abs(fitresult[:ncomponents*2])[:, None]
            if (type(qshift) is bool) and qshift:
                self.qshifts[well_idx] = fitresult[qshift_loc]
            elif type(qshift) in (float, int, np.float64, np.int64):
                self.qshifts[well_idx] = qshift
            else:
                self.qshifts[well_idx] = 0
            if (type(scatter) is bool) and scatter:
                self.scatters[well_idx] = fitresult[-1]
            elif type(scatter) in (float, int, np.float64, np.int64):
                self.scatters[well_idx] = scatter
            else:
                self.scatters[well_idx] = 0
            # well_sim below is already rescaled by peak
            try:
                self.flt_fit[:, well_idx] = self.well_sim(well_idx)
            except (ValueError, RuntimeError):
                for well in well_idx:
                    self.flt_fit[:, well] = self.well_sim(well)

        amps = self.flt_components[:ncomponents, :]
        taus = self.flt_components[ncomponents:, :]
        # Compute intensity weighted average lifetime
        with np.errstate(divide='ignore', invalid='ignore'):
            self.lifetime = np.sum(amps*taus**2, axis=0) / \
                np.sum(amps*taus, axis=0)

        # Moment Adjustment
        # Subtract the moment of the irf from the raw moment
        self.moment = self.raw_moment - np.median(irf.raw_moment)

        # make other metrics match lifetime where data was not fit (not to say that there wasnt)
        # data there from the empty well, but it clutters things in the screen readout
        for metric in [self.moment, self.raw_moment, self.peak, self.intensity, self.ratio]:
            metric[np.isnan(self.lifetime)] = np.nan

        # NOTE need for transpose in waveforms below
        # change data loading so its always 1 waveform per row?
        if self.kwargs.get('save', False):
            np.savez(os.path.join('data', 'processed',
                     os.path.basename(self.path).split('.')[0]+'.npz'),
                     x=self.time,
                     y=self.waveforms.T,
                     fit=self.flt_fit)

        return self

    def convolve(self, lifetime_coeff):
        """Application of the Trapezoid approximation for convolution of directly measured IRF
        Adapted from Talbot et al. J. Fluoresc (2015) 25:1169-1182 Equation 10a
        https://link.springer.com/article/10.1007/s10895-015-1583-4

        Attempts to compute equation 10(a) from above article by first separating out exponential
        term and computing cumsum (very fast). This may fail though due to overflow,
        usually at np.exp(1.e03). When it fails, must keep exponential term together and more
        exaustively compute the summation using self.tri for collecting appropriate components.

        Extrememly short lifetimes may also cause overflow in c1IRF and c2IRF, usually due to
        distance kernel having unrealizitically short distances.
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
            ncomponents = lifetime_coeff.size//2
        except AttributeError:
            lifetime_coeff = np.array(lifetime_coeff)
            ncomponents = lifetime_coeff.size//2
        # TODO: This is a temporary fix to handle when jumping between multiple component fits
        # might be able to eliminate by getting rid of need to split up components by shrinking
        # window where convolution occurs
        if self.convolution_components.shape[0] != ncomponents:
            self.convolution_components = np.zeros(
                (ncomponents, self.npts))
        # take abs to ensure no negative components in fit routines without bounds (lm)
        amps, taus = np.abs(lifetime_coeff.reshape(2, -1))

        c1IRF = (taus*(taus/self.dt*(np.exp(self.dt/taus)-1)-1)
                 )[:, None] * self.shifted_irf
        c2IRF = (taus*(np.exp(self.dt/taus) - taus/self.dt*(np.exp(self.dt/taus)-1))
                 )[:, None] * np.concatenate((self.shifted_irf[1:], self.shifted_irf[:1]))
        IRF = (c1IRF + c2IRF)/2

        exponent = self.time/taus[:, None]
        # breaking it into a for loop costs a few microseconds (~4) when operiating with
        # the fast method on 2 components but allows the fast method to be used when mixing
        # very short lifetimes with long ones (the very short ones use the triangle method)
        for idx, tau in enumerate(taus):
            with np.errstate(over='raise'):
                try:
                    self.convolution_components[idx] = np.exp(-exponent[idx]) * \
                        np.cumsum(np.exp(exponent[idx]) * IRF[idx])

                except FloatingPointError:

                    self.convolution_components[idx] = np.sum(IRF[idx] *
                                                              np.exp(-self.tri*self.dt/tau) *
                                                              self.ones_tri, axis=1)
        convolution = np.dot(amps, self.convolution_components)

        return convolution

    def build_fit_func(self, ncomponents, method, qshift, scatter, waveform):
        # Amps, Taus
        flt_bounds = [[0, 2]] * ncomponents + [[.5, 6]] * ncomponents
        # NOTE: initial conditions cruicial for LM algorithm
        flt_guess = [1/ncomponents]*ncomponents + [2.]*ncomponents
        qshift_loc = None

        if (type(qshift) is bool) and qshift:
            if (type(scatter) is bool) and scatter:
                qshift_loc = -2
                flt_bounds = flt_bounds+[[0, 4]]+[[0, 2]]
                flt_guess = flt_guess+[0.87]+[.01]
            else:
                qshift_loc = -1
                flt_bounds = flt_bounds+[[0, 4]]
                flt_guess = flt_guess+[0.87]
        elif (type(scatter) is bool) and scatter:
            flt_bounds = flt_bounds+[[0, 2]]
            flt_guess = flt_guess+[.01]

        # Decorator factories for applying qshift, scatter and computer error of fit
        def compute_error_func(method):
            def decorator(convolution):
                def wrapper(fit_coeff):
                    residual = convolution(fit_coeff) - waveform
                    if method == 'lm':
                        if residual.ndim > 1:
                            return residual.flatten()
                        else:
                            return residual
                    else:
                        return np.sum(residual**2)
                return wrapper
            return decorator

        def fit_scatter(scatter):
            def decorator(convolution):
                if (type(scatter) is bool) and scatter:
                    def wrapper(fit_coeff):
                        return convolution(fit_coeff)+fit_coeff[-1]*self.shifted_irf
                elif type(scatter) in (float, int, np.float64, np.int64):
                    def wrapper(fit_coeff):
                        return convolution(fit_coeff)+scatter*self.shifted_irf
                # Otherwise do nothing
                else:
                    def wrapper(fit_coeff):
                        return convolution(fit_coeff)
                return wrapper
            return decorator

        def fit_qshift(qshift):
            def decorator(convolution):
                if (type(qshift) is bool) and qshift:
                    def wrapper(fit_coeff):
                        self.shifted_irf = shift(
                            self.irf, fit_coeff[qshift_loc])
                        return convolution(fit_coeff)
                else:
                    # Otherwise do nothing, q-shift already applied in head of self.fit()
                    def wrapper(fit_coeff):
                        return convolution(fit_coeff)
                return wrapper
            return decorator

        def convolution(fit_coeff):
            lifetime_coeff = fit_coeff[:ncomponents*2]
            return self.convolve(lifetime_coeff)

        @compute_error_func(method)
        @fit_scatter(scatter)
        @fit_qshift(qshift)
        def fit_func(fit_coeff): return convolution(fit_coeff)

        return fit_func, flt_bounds, flt_guess, qshift_loc

    def well_sim(self, well_idx):
        """Simulates waveform of given well once fit

        Parameters
        ----------
        well_idx : int
            ID of well to be simulated (zero index)
            i.e. 1536 well plate has wells from 0-1535

        Returns
        -------
        np.array
            Simulated waveform of well
        """

        self.shifted_irf = shift(self.irf, self.qshifts[well_idx])
        convolution = self.convolve(self.flt_components[:, well_idx])
        convolution = convolution+self.scatters[well_idx]*self.shifted_irf
        convolution = convolution*self.peak[well_idx]
        return convolution
