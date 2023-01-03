import numpy as np
import os
from scipy.optimize import minimize, differential_evolution, least_squares
from scipy.ndimage import shift
from src.mvmfile import mvmfile


class lifetime(mvmfile):
    def __init__(self, path, params=None, **kwargs):
        """Instantiate lifetime plate
        Args:
            path (str): full path to lifetime mvm
            params: parameters for parsing lifetime data, np.array expected

        Known issues:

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

        self.peak = np.zeros(self.metadata['Nwells'])
        self.intensity = np.zeros(self.metadata['Nwells'])
        self.moment = np.zeros(self.metadata['Nwells'])
        self.ratio = np.zeros(self.metadata['Nwells'])
        self.time = self.abcissa

        self.compute_metrics()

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

    def fit(self, irf, ncomponents=1, method='lm', fit_qshift=False):
        """
        irf (mvm oject): pre-loaded IRF MVMfile object OR path to IRF
        ncomponents: number of exponentials to fit with
        fit_params: None to use defaults, otherwise must be of form XXX and match ncomponents


        Known issues:


        """

        def chi_sq(lifetime_coeff):
            # NOTE: technically residual sum of squares, FLTPR fit does not perform well
            # when using actual chi-square equation, which is technically just RSS of the
            # pearson residual. FLT data is not poisson(?), so this is probably why.
            convolution = self.convolve(lifetime_coeff, fit_qshift=fit_qshift)
            residual = (convolution - self.waveform)[self.fit_range]
            chi_sq = np.sum((residual**2))
            return chi_sq

        # Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf, lifetime):
            irf = lifetime(irf)

        # recompute metrics if irf shows need for channel flip
        if self.primary_channel != irf.primary_channel:
            self.primary_channel = irf.primary_channel
            self.compute_metrics()

        self.irf = np.mean(irf.ordinate, axis=1)

        if len(self.irf) != len(self.abcissa):
            raise ValueError('IRF and Data dont match in size')

        self.dt = np.median(np.diff(irf.abcissa))
        self.ncomponents = ncomponents

        self.fitresults = np.zeros(
            [ncomponents*2, self.metadata['Nwells']])
        self.qshifts = np.zeros(self.metadata['Nwells'])

        self.lifetimesim = np.zeros(
            [self.metadata['data_rows'], self.metadata['Nwells']])

        if fit_qshift:

            # Amps, Taus, q-shift
            bounds = [[.1, 10*np.nanmedian(self.peak)]] * \
                ncomponents + [[1, 10]]*ncomponents + [[0, 2]]

            # NOTE: initial conditions cruicial for LM algorithm. Below seem to work well
        # for 1 and 2 component fits of af488 and for screens whereas setting
        # tau to 2 and q to 0 did not work in some screen testing.
            guess = [np.nanmedian(self.peak)]*ncomponents + \
                [2.]*ncomponents+[0.87]
        else:
            # Amps, Taus
            bounds = [[.1, 10*np.nanmedian(self.peak)]] * \
                ncomponents + [[1, 10]]*ncomponents
            guess = [np.nanmedian(self.peak)]*ncomponents + [2.]*ncomponents

        # Only fit waveforms in the primary channel, rotate so one full waveform per row
        waveforms = self.ordinate[:,
                                  self.primary_channel::self.metadata['nchannels']].T
        for i, self.waveform in enumerate(waveforms):

            # Check to see if there is any signal
            # If signal is too low, results in lifetime/delta lifetime of NaN
            # Whether or not these should not be fit (they can be), should be deterimined
            # likely a problem well, though, so NAN serves as a good way to flag these.

            if (self.peak[i] < 15) | np.isnan(self.peak[i]):  # was 10, let it some bad scans
                continue

            if method == 'differential-evolution':
                # NOTE: takes 5min per plate for 1 component for no apparent benefit in lifetime
                # But q-shifts are different
                def fit_func(lifetime_coeff): return chi_sq(
                    lifetime_coeff)  # convolve and return chi-sq
                fitresult = differential_evolution(fit_func, bounds)['x']

            elif method == 'lm':
                def fit_func(lifetime_coeff): return (self.convolve(
                    lifetime_coeff)-self.waveform)[self.fit_range]  # convolve and return residual
                fitresult = least_squares(fit_func, x0=guess, method='lm').x

            elif method == 'minimize':
                def fit_func(lifetime_coeff): return chi_sq(
                    lifetime_coeff)
                fitresult = minimize(
                    fit_func, x0=guess, bounds=bounds).x

            else:
                raise ValueError('Method \''+method+'\' not recognized')

            # [amps...,taus...], ensure positive
            self.fitresults[:, i] = np.abs(fitresult[:self.ncomponents*2])
            if fit_qshift:
                self.qshifts[i] = fitresult[-1]
            else:
                self.qshifts[i] = 0
            self.lifetimesim[:, i] = self.convolve(fitresult)

        amps = self.fitresults[:ncomponents, :]
        taus = self.fitresults[ncomponents:, :]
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

        if self.kwargs.get('save', False):
            np.savez(os.path.join('data', 'processed',
                                  os.path.basename(self.path).split('.')[0]+'.npz'),
                     abcissa=self.abcissa,
                     ordinate=self.ordinate[:,
                                            self.primary_channel::self.metadata['nchannels']],
                     fit=self.lifetimesim,
                     fit_range=self.abcissa[self.fit_range][[0, -1]],
                     params=self.params)

        return self

    def convolve(self, lifetime_coeff, fit_qshift=False):
        '''
        Application of the Trapezoid approximation for convolution of directly measured IRF
        Adapted from Talbot et al. J. Fluoresc (2015) 25:1169-1182 Equation 10a
        https://link.springer.com/article/10.1007/s10895-015-1583-4

        Attempts to compute equation 10(a) from above article by first separating out exponential
        term and computing cumsum (very fast). This may fail though due to overflow,
        usually at np.exp(1.e03). When it fails, must keep exponential term together and more
        exaustively compute the summation, which includes computation of matrix diagionals
        of an outer product.

        Fast computation of sum of matrix diagonals adapted from
        https://stackoverflow.com/questions/35066820/direct-way-to-generate-sum-of-all-parallel-diagonals-in-numpy-pandas/35067193
        Using a shifted trace is slower than some of the other options but seems faster when
        dealing with larger arrays.
        '''
        ncomponents = self.ncomponents
        # take abs to ensure no negative components in fit routines without bounds (lm)
        amps, taus = np.abs(np.split(lifetime_coeff[:ncomponents*2], 2))
        if fit_qshift:
            qshift = lifetime_coeff[-1]
            shifted_irf = shift(self.irf/np.max(self.irf), qshift)
        else:
            shifted_irf = self.irf/np.max(self.irf)

        c1IRF = (taus*(taus/self.dt*(np.exp(self.dt/taus)-1)-1)
                 )[:, None] * shifted_irf
        c2IRF = (taus*(np.exp(self.dt/taus) - taus/self.dt*(np.exp(self.dt/taus)-1))
                 )[:, None] * np.concatenate((shifted_irf[1:], shifted_irf[:1]))
        IRF = (c1IRF + c2IRF)/2

        exponent = self.time/taus[:, None]
        with np.errstate(over='raise'):
            try:
                convolution_components = np.exp(-exponent) * \
                    np.cumsum(np.exp(exponent) * IRF, axis=1)

            except FloatingPointError:
                # Below if mathematically true way to solve problem but in practice only happens
                # for very short taus (i.e. 0.1, usually at boundary conditions). In these cases
                # convolution components ends up effectively being zero. Way faster to just do that!

                # # compute outer product
                # outer = IRF[:, :, None] * \
                #     np.exp(-np.arange(len(self.waveform)) *
                #            self.dt/taus[:, None])[:, None, :]
                # # sum diagonals of outer product
                # convolution_components = np.array([np.trace(np.rot90(outer, axes=(
                #     1, 2)), offset=i, axis1=1, axis2=2)
                #     for i in range(self.waveform.size-1, -1, -1)]).T

                convolution_components = exponent*0

        convolution = np.dot(amps, convolution_components)
        return convolution
