import numpy as np
import os
from scipy.optimize import minimize
from scipy.signal import lfilter
from src.mvmfile import mvmfile


class legacy_lifetime(mvmfile):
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

    def fit(self, irf, ncomponents=1, method='lm'):
        """
        irf (mvm oject): pre-loaded IRF MVMfile object OR path to IRF
        ncomponents: number of exponentials to fit with
        fit_params: None to use defaults, otherwise must be of form XXX and match ncomponents


        Known issues:


        """

        def chi_sq(lifetime_coeff):
            convolution = self.convolve(lifetime_coeff)
            residual = convolution - self.waveform

            chi_sq = np.sum(residual[self.fit_range]**2)
            return chi_sq

        # Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf, legacy_lifetime):
            irf = legacy_lifetime(irf)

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

        # 1 component initial conditions
        initialConditions = np.array([1., 2.])
        lower_bound = np.array([0.1, 0.1])
        upper_bound = np.array([50, 50])

        mybounds = np.stack([lower_bound, upper_bound], axis=1)

        self.laser = self.laser_interpolate()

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

            # Perform the minimization
            def fit_func(x): return self.lifetime_fit(x, self.waveform)

            # don't fit if it was an empty well

            # NEED to define initialCondtiions and bounds
            results = minimize(
                fit_func, initialConditions, bounds=mybounds)

            self.fitresults[:, i] = results.x  # [amp1, tau1, amp2, tau2]
            self.lifetimesim[:, i] = self.lifetime_sim(results.x)

        amps = self.fitresults[::2, :]
        taus = self.fitresults[1::2, :]
        # Compute intensity weighted average lifetime

        norm_coeff = np.sum(amps*taus, axis=0)
        with np.errstate(divide='ignore', invalid='ignore'):
            a_normed = amps*taus/norm_coeff
        avgtau = np.sum(a_normed*taus, axis=0)

        self.lifetime = avgtau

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

    def laser_interpolate(self):

        # IRF interpolation, a better way should be found for this.
        # Can be accomplished easily using scipy shift
        N = len(self.irf)
        FullShift = np.zeros(N)

        FullShift[2:N-1] = self.irf[1:N-2]

        # Interpolate using Bessel's formula to find the points halfway between the
        # measured points.  This is based off of the shifted waveform.
        b1 = 3./256.
        b2 = -25./256.
        b3 = 150./256.
        HalfShift = np.zeros(N)

        HalfShift[2:N-3] = (b1*(FullShift[5:N]+FullShift[:N-5]) +
                            b2*(FullShift[4:N-1]+FullShift[1:N-4]) +
                            b3*(FullShift[3:N-2]+FullShift[2:N-3]))

        ShiftedLaser = np.concatenate((FullShift[1:], [0]))
        # Fullshift is IRF shifted right one index
        # halfshift is interpolated values at the half interval (between indicies)
        # shfited laser is just the original IRF

        return [FullShift, HalfShift, ShiftedLaser]

    def convolute(self, exp_components):
        """
        Args:
            exp_components: 1d Vector of form [a1,tau1,a2,tau2, etc.]
        """
        amps = exp_components[::2]
        taus = exp_components[1::2]

        # Scatter and Shift capabilities could be added here
        def fluor_decay(dt, tau, laserprofile):
            [FullShift, HalfShift, ShiftedLaser] = laserprofile

            a = np.exp(-dt/tau)
            b = dt/6
            c = np.exp(-dt/(2*tau))

            e = b*(a*FullShift+4.*HalfShift*c+ShiftedLaser)
            f = lfilter(a**np.arange(0, len(FullShift)-2+1),
                        1, np.concatenate(([0], e[1:])))

            return f

        A = np.array([amp for amp in amps])

        F = np.stack([fluor_decay(self.dt, tau, self.laser) for tau in taus])

        # Create full decay profile
        convolution = np.dot(A, F)
        return convolution, A, F

    def lifetime_fit(self, exp_components, waveform):

        convolution, A, F = self.convolute(exp_components)
        residual = convolution - waveform
        chisquared = np.sum((residual[self.fit_range]**2))

        return chisquared

    def lifetime_sim(self, exp_components):

        convolution, A, F = self.convolute(exp_components)

        return convolution
