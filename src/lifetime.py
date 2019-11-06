import numpy as np

from scipy.optimize import minimize
from scipy.signal import lfilter
from src.mvmfile import mvmfile

class lifetime(mvmfile):
    def __init__(self, path, params=None):
        """Instantiate lifetime plate
        Args:
            path (str): full path to lifetime mvm
            params: parameters for parsing lifetime data, np.array expected
        """
        ##process lifetime MVMfile using MVMFile class
        super().__init__(path)
        assert self.type == 'Lifetime', 'mvm is not a lifetime file'
        
        if params == None:
            params = np.zeros(8)
            params[0] =  5; # Ch1 Low: Time (ns)
            params[1] = 30; # Ch1 High: Time (ns)
            params[2] = 50; # Ch2 Low: Time (ns)
            params[3] = 80; # Ch2 High: Time (ns)
            params[4] =  0; # Lifetime Fit Low: Time (ns)
            params[5] = 50; # Lifetime Fit High: Time (ns)
            params[6] =  0; # Ch1 Offset
            params[7] = 60; # Ch2 Offset
            
        self.params = params
        
       
        ##Find the index position of the nearest points on x-axis to the selected params
        xindex = np.abs(np.floor(self.abcissa)-params[:,np.newaxis]).argmin(axis=1)
        channel_ranges = [np.arange(xindex[0],xindex[1]+1), #ch1, 
                          np.arange(xindex[2],xindex[3]+1)] #ch2
        self.fit_range = np.arange(xindex[4],xindex[5]+1)# +1 to make end inclusive in range
        
        nchannels = self.metadata['nchannels']
        reduced_columns = int(self.metadata['data_columns']/nchannels)
#         peak = np.zeros([nchannels, self.metadata['Nwells']])
#         intensity = np.zeros([nchannels, self.metadata['Nwells']])
#         moment = np.zeros([nchannels,self.metadata['Nwells']])
        #above didnt work when 1 channel data, or incomplete plates, probably.
        #introduced reduced_columns instead since Nwells is always plate size.
        peak = np.zeros([nchannels, reduced_columns])
        intensity = np.zeros([nchannels, reduced_columns])
        moment = np.zeros([nchannels,reduced_columns])
        ratio = np.zeros(self.metadata['data_columns'])
                          
        for idx in range(nchannels):
            peak[idx,: ] = np.max(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0)
            
            intensity[idx,:] = np.sum(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0) 
           
            moment[idx,:] = np.sum((self.ordinate[channel_ranges[idx],idx::nchannels]*
                                    self.abcissa[channel_ranges[idx],np.newaxis]),axis=0)/(
                np.sum(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0))-params[6+idx]
           
        #if nchannels was 2 idx should exit at 1, then calculate ratio
        if(idx == 1):
            ratio = np.max(self.ordinate[channel_ranges[0],::2],axis=0)/\
            np.max(self.ordinate[channel_ranges[1],1::2],axis=0)
        
        self.moment = moment
        self.intensity = intensity
        self.ratio = ratio
        self.peak = peak

    def fit(self, irf, ncomponents = 1, fit_params = None):
        """
        irf (mvm oject): pre-loaded IRF MVMfile object OR path to IRF
        ncomponents: number of exponentials to fit with
        fit_params: None to use defaults, otherwise must be of form XXX and match ncomponents
        
        """
        ## need to add stuff to handle fit_params != None, ie when wnat to set initial conditions
        
        #Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf,mvmfile):
            irf = lifetime(irf)
        
        initialConditions = np.array([1.,2.]) #1 component initial conditions
        lower_bound = np.array([0.1,0.1])
        upper_bound = np.array([50,50])

        mybounds = np.stack([lower_bound,upper_bound],axis = 1)
        
        
        self.irf = np.mean(irf.ordinate,axis = 1)
        self.laser = self.laser_interpolate()
        self.ncomponents = ncomponents
        
        if len(self.irf) != len(self.abcissa):
            raise ValueError('IRF and Data dont match in size')
            
        self.dt = np.median(np.diff(irf.abcissa))
        
        self.fitresults = np.zeros([ncomponents*2+1,self.metadata['data_columns']]) #+1 for average intensity tau
        
        self.lifetimesim = np.zeros([self.metadata['data_rows'],self.metadata['data_columns']])
        
       
        #If 2 channel data, skip the second channel and fit channel 1 only
        for i in range(0,self.metadata['data_columns'],self.metadata['nchannels']):

            #Select waveform for fitting
            waveform = self.ordinate[:,i]

            # Check to see if there is any signal
            if np.max(waveform[self.fit_range]) < 10:
                continue

            #Perform the minimization
            fit_func = lambda x: self.lifetime_fit(x,waveform)


            ##NEED to define initialCondtiions and bounds
            results = minimize(fit_func, initialConditions, bounds = mybounds)
            self.fitresults[:ncomponents*2,i] = results.x # [amp1, tau1, amp2, tau2]
            self.lifetimesim[:,i] = self.lifetime_sim(results.x)
        
        avgtau = np.zeros(self.metadata['data_columns'])
        
        def div0(n,d):
            return n/d if d else 0.0
        
        for i in range(self.metadata['data_columns']):
            amps = self.fitresults[::2,i]
            taus = self.fitresults[1::2,i]
            
            norm_coeff = np.sum(amps*taus)
            a_normed = np.array([div0(value,norm_coeff) for value in amps*taus])
            avgtau[i] = np.sum(a_normed*taus)
            
        self.fitresults[-1,:] = avgtau
        self.lifetime = avgtau[::2] # No need to keep channel 2 data FIX THIS SO NOT NEEDED!
        
        
        ##Moment Adjustment
        #Subtract the moment of the irf from the raw moment
        #HI you probably have an issue here for 1 channel data!! Does that happen?
        #anyway, see legacy code.
        self.moment[0,:] = self.moment[0,:] - np.median(irf.moment)
        return self
    
    def laser_interpolate(self):
        
        ##IRF interpolation, a better way should be found for this.
        N = len(self.irf)
        FullShift = np.zeros(N)
        
        FullShift[2:N-1] = self.irf[1:N-2]
        
        # Interpolate using Bessel's formula to find the points halfway between the
        # measured points.  This is based off of the shifted waveform.
        b1 = 3./256.
        b2 = -25./256.
        b3 = 150./256.
        HalfShift = np.zeros(N)

        HalfShift[2:N-3] = (b1*(FullShift[5:N]+FullShift[:N-5])+
                            b2*(FullShift[4:N-1]+FullShift[1:N-4])+
                            b3*(FullShift[3:N-2]+FullShift[2:N-3]))
        
        ShiftedLaser = np.concatenate((FullShift[1:],[0]))
        
        return [FullShift,HalfShift,ShiftedLaser]
        
        
    def convolute(self,exp_components):
        """
        exp_components: 1d Vector of form [a1,tau1,a2,tau2, etc.]
        """
        amps = exp_components[::2]
        taus = exp_components[1::2]
        
        #Scatter and Shift capabilities could be added here
        
        def fluor_decay(dt, tau, laserprofile):
            [FullShift,HalfShift,ShiftedLaser] = laserprofile
            
            a = np.exp(-dt/tau)
            b = dt/6
            c = np.exp(-dt/(2*tau))

            e = b*(a*FullShift+4.*HalfShift*c+ShiftedLaser)
            f = lfilter(a**np.arange(0,len(FullShift)-2+1),1,np.concatenate(([0],e[1:])))
            
            
#             f = np.convolve(np.concatenate(([0],e[1:])), a**np.arange(0,len(FullShift)-2+1), mode='valid')
#             #lfilter(b, [1.0], x)[:, len(b) - 1:]

            return f
        
        A = np.array([amp for amp in amps])
        
        F = np.stack([fluor_decay(self.dt,tau,self.laser) for tau in taus])
        
        #Create full decay profile
        convolution = np.dot(A,F)
        return convolution, A, F
    
    
    def lifetime_fit(self,exp_components,waveform):
      
        convolution, A, F = self.convolute(exp_components)
        residual = convolution - waveform
        chisquared = np.sum((residual[self.fit_range]**2))
        
        return chisquared
    
    def lifetime_sim(self,exp_components):
        
        convolution, A, F = self.convolute(exp_components)
        
        return convolution
                    
    
                