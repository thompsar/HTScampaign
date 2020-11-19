import numpy as np
import os
from scipy.optimize import minimize
from scipy.signal import lfilter
from src.mvmfile import mvmfile

class lifetime(mvmfile):
    def __init__(self, path, params=None,**kwargs):
        """Instantiate lifetime plate
        Args:
            path (str): full path to lifetime mvm
            params: parameters for parsing lifetime data, np.array expected
        
        Known issues:
        
        """
        ##process lifetime MVMfile using MVMFile class
        super().__init__(path)
        assert self.type == 'Lifetime', 'mvm is not a lifetime file'
        self.__dict__.update(**kwargs)
        self.kwargs = kwargs
        
        if params == None:
            params = np.zeros(8)
            params[0] =  5; # Ch1 Low: Time (ns)
            params[1] = 30; # Ch1 High: Time (ns)
            params[2] = 50; # Ch2 Low: Time (ns)
            params[3] = 80; # Ch2 High: Time (ns)
            params[4] =  0; # Lifetime Fit Low: Time (ns)
            params[5] = 50; # Lifetime Fit High: Time (ns)
            params[6] =  12; # Ch1 Offset
            params[7] = 61; # Ch2 Offset
            
#             if flip_channels:
#                 params[4] = 50; # Lifetime Fit Low: Time (ns)
#                 params[5] = 100; # Lifetime Fit High: Time (ns)
            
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
                          
        #If Flip channels is true (for when OFP is used, channel 2 is used for primary detection), flip the data order
        #such that the first row is always the primary channel. This will cause problems if flag is true and nchan = 1
        #Check to see if data is likely IRF (few data columns) AND in channel 2, flip for accurate moment calc
        #and other metrics that matter less
        flip_channels = ((self.abcissa[self.ordinate[:,0].argmax()] > 40) & (self.metadata['data_columns']<20))
        
        for idx in range(nchannels):
#             peak[idx^flip_channels,: ] = np.max(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0)
            
#             intensity[idx^flip_channels,:] = np.sum(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0) 
           
#             moment[idx^flip_channels,:] = np.sum((self.ordinate[channel_ranges[idx],idx::nchannels]*
#                                     self.abcissa[channel_ranges[idx],np.newaxis]),axis=0)/(
#                 np.sum(self.ordinate[channel_ranges[idx],idx::nchannels],axis=0))-params[6+idx]
            
            peak[idx,: ] = np.max(self.ordinate[channel_ranges[idx+0^flip_channels],idx::nchannels],axis=0)
            
            intensity[idx,:] = np.sum(self.ordinate[channel_ranges[idx+0^flip_channels],idx::nchannels],axis=0) 
           
            moment[idx,:] = np.sum((self.ordinate[channel_ranges[idx+0^flip_channels],idx::nchannels]*
                                    self.abcissa[channel_ranges[idx+0^flip_channels],np.newaxis]),axis=0)/(
                np.sum(self.ordinate[channel_ranges[idx+0^flip_channels],idx::nchannels],axis=0))  #-params[6+idx]
           
        #if 2 channel calculate ratio
        if(nchannels == 2):
#             ratio = np.max(self.ordinate[channel_ranges[0],0^flip_channels::2],axis=0)/\
#             np.max(self.ordinate[channel_ranges[1],1^flip_channels::2],axis=0)

            #This will not be correct if Ch1/Ch2 flipped and an IRF is not loaded (which triggers flip)
            ratio = np.max(self.ordinate[channel_ranges[0],0::2],axis=0)/\
            np.max(self.ordinate[channel_ranges[1],1::2],axis=0)
        
        self.raw_moment = moment #save for perfomring IRF corrected moment
        self.moment = moment - params[6:,np.newaxis][:nchannels] #correct moment for inherent offset
        self.intensity = intensity
        self.ratio = ratio
        self.peak = peak

    def fit(self, irf, ncomponents = 1, fit_params = None, idxs = None):
        """
        irf (mvm oject): pre-loaded IRF MVMfile object OR path to IRF
        ncomponents: number of exponentials to fit with
        fit_params: None to use defaults, otherwise must be of form XXX and match ncomponents
        
        
        Known issues:
        
        
        """
        ## need to add stuff to handle fit_params != None, ie when wnat to set initial conditions
        
        #Check to see if irf is path or mvm, load mvm if path
        if not isinstance(irf,lifetime):
            irf = lifetime(irf)
        
        self.irf = np.mean(irf.ordinate,axis = 1)
        
        #flip channels if IRF peak is > 40ns, this means channel 2 is primary channel
        flip_channels = self.abcissa[self.irf.argmax()] > 40
        
        if flip_channels:
            self.params[4] = 50; # Lifetime Fit Low: Time (ns)
            self.params[5] = 100; # Lifetime Fit High: Time (ns)
            
            #this is duplicate code from above, CLEAN THIS UP!!
            ##Find the index position of the nearest points on x-axis to the selected params
            xindex = np.abs(np.floor(self.abcissa)-self.params[:,np.newaxis]).argmin(axis=1)
            channel_ranges = [np.arange(xindex[0],xindex[1]+1), #ch1, 
                              np.arange(xindex[2],xindex[3]+1)] #ch2
            self.fit_range = np.arange(xindex[4],xindex[5]+1)# +1 to make end inclusive in range
            
            self.ratio = 1/self.ratio #ratio must be flipped to account for channel switch
        
        initialConditions = np.array([1.,2.]) #1 component initial conditions
        lower_bound = np.array([0.1,0.1])
        upper_bound = np.array([50,50])

        mybounds = np.stack([lower_bound,upper_bound],axis = 1)
        
        
        
        self.laser = self.laser_interpolate()
        self.ncomponents = ncomponents
        
        if len(self.irf) != len(self.abcissa):
            raise ValueError('IRF and Data dont match in size')
            
        self.dt = np.median(np.diff(irf.abcissa))
        
        #Simplifying this, there seems no reason to store avg tau with this, causes confusion since it is store
        #later in self.lifetime
        #self.fitresults = np.zeros([ncomponents*2+1,self.metadata['data_columns']]) #+1 for average intensity tau
        #new version
        self.fitresults = np.zeros([ncomponents*2,self.metadata['data_columns']])
        
        self.lifetimesim = np.zeros([self.metadata['data_rows'],self.metadata['data_columns']])
        
       
        #If 2 channel data, skip the second channel and fit channel 1 only
        #unless OFP is in the second channel, then flip
        for i in range(0^flip_channels,self.metadata['data_columns'],self.metadata['nchannels']) if idxs is None else np.array(idxs)*self.metadata['nchannels']+0^flip_channels:

            #Select waveform for fitting
            
            waveform = self.ordinate[:,i]

            # Check to see if there is any signal
            # If signal is too low, results in lifetime/delta lifetime of NaN
            # Whether or not these should not be fit (they can be), should be deterimined
            #likely a problem well, though, so NAN serves as a good way to flag these.
            if np.max(waveform[self.fit_range]) < 10:
                continue

            #Perform the minimization
            fit_func = lambda x: self.lifetime_fit(x,waveform)
            
            #don't fit if it was an empty well
            if ~np.isnan(waveform).all():
                ##NEED to define initialCondtiions and bounds
                results = minimize(fit_func, initialConditions, bounds = mybounds)
                #no need for below slicing since avg tau is not stored in fitresults now 
    #             self.fitresults[:ncomponents*2,i] = results.x # [amp1, tau1, amp2, tau2]

                self.fitresults[:,i] = results.x # [amp1, tau1, amp2, tau2]
                self.lifetimesim[:,i] = self.lifetime_sim(results.x)
        
        
############ Eliminating for loop below in favor of broadcasting####
        
#         avgtau = np.zeros(self.metadata['data_columns'])
        
# #         def div0(n,d):
# #             return n/d if d else 0.0
        
#         for i in range(self.metadata['data_columns']):
#             amps = self.fitresults[::2,i]
#             taus = self.fitresults[1::2,i]
            
#             norm_coeff = np.sum(amps*taus)
#             with np.errstate(divide = 'ignore',invalid = 'ignore'):
#                 a_normed = np.array([value/norm_coeff for value in amps*taus])
# #             a_normed = np.array([div0(value,norm_coeff) for value in amps*taus])
#             avgtau[i] = np.sum(a_normed*taus)
#         #no longer storing avgtau here, can be computed later
#         #this needs to be revisited since only doing 1 component, make sure correct for multiple
# #         self.fitresults[-1,:] = avgtau

######################################################################
        amps = self.fitresults[::2,:]
        taus = self.fitresults[1::2,:]
        norm_coeff = np.sum(amps*taus, axis = 0)
        with np.errstate(divide = 'ignore',invalid = 'ignore'):
            a_normed = amps*taus/norm_coeff
        avgtau = np.sum(a_normed*taus, axis = 0)


        self.lifetime = avgtau[0^flip_channels::2]
        
        
        ##Moment Adjustment
        #Subtract the moment of the irf from the raw moment
        #HI you probably have an issue here for 1 channel data!! Does that happen?
        #anyway, see legacy code.
        #self.moment[0,:] = self.moment[0,:] - np.median(irf.moment)
        
        #only subtract irf moment from appropriate channel, other channel has already been adjusted by params
        self.moment[0^flip_channels,:] = self.raw_moment[0^flip_channels,:] - np.median(irf.raw_moment) # to handle OFP data
        
        #flip all metrics so the "primary channel" is the first in the array
        self.moment = self.moment[[0^flip_channels,1^flip_channels],:]
        self.intensity = self.intensity[[0^flip_channels,1^flip_channels],:]
        self.peak = self.peak[[0^flip_channels,1^flip_channels],:]
        
        if self.kwargs.get('save',False):
            np.savez(os.path.join('data','processed',os.path.basename(self.path).split('.')[0]+'.npz'),abcissa = self.abcissa, ordinate =self.ordinate[:,0^flip_channels::2],fit = self.lifetimesim[:,0^flip_channels::2])
        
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
        Args:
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
                    
    
                