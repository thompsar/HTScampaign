import numpy as np
import os
from src.mvmfile import mvmfile
from scipy.optimize import lsq_linear


class spectral(mvmfile):
    def __init__(self, path, params=None, plate_format=2, si_filter=0.25, **kwargs):
        """Instantiate spectral plate
        Args:
            path (str): full path to spectral mvm
            params: parameters for parsing spectral data, np.array expected
            plate_format user supplied list for control wells (zero indexed) OR common layouts (int)
                1: 384 well: First two columns
                2: 1536 well: First and last 4 columns
                3: 1536 well: First 2, middle 4, last 2 columns
            si_filter: percent of control wells (top and bottom extrema) to exclude
                       from si calculation

        Known issues:
        - SI is not correct if there are multiple constructs on the same plate. This can be fixed
          at a minimum using plate_format as list
        """

        # process spectral MVMfile using MVMFile class
        super().__init__(path)
        assert self.type == 'Spectral', 'mvm is not a spectral file'
        self.__dict__.update(**kwargs)
        self.kwargs = kwargs

        if params is None:
            params = np.zeros(8)

            # Determine if red-shifted pairs are being used
            if self.abscissa[np.argmax(self.ordinate[:, 0])] > 540:
                #                 print('Using red-shifted parameters')
                #                 params[0] = 550 # Sum Low:  Wavelength (nm)
                #                 params[1] = 800 # Sum High: Wavelength (nm)
                #                 params[2] = 543 # Donor Low:  Wavelength (nm)
                #                 params[3] = 555 # Donor High: Wavelength (nm)
                #                 params[4] = 576 # Acceptor Low:  Wavelength (nm) 590
                #                 params[5] = 596 # Acceptor High: Wavelength (nm)610
                #                 params[6] = 550 # SI Low:  Wavelength (nm) #rising edge
                #                                   of the OFP spectrum to avoid acceptor
                #                 params[7] = 580 # SI High: Wavelength (nm)

                # trying new parameters
                params[0] = 550  # Sum Low:  Wavelength (nm)
                params[1] = 800  # Sum High: Wavelength (nm)
                params[2] = 545  # Donor Low:  Wavelength (nm)
                params[3] = 565  # Donor High: Wavelength (nm)
                params[4] = 700  # Acceptor Low:  Wavelength (nm) 590
                params[5] = 720  # Acceptor High: Wavelength (nm)610
                # SI Low:  Wavelength (nm) #rising edge of the OFP spectrum to avoid acceptor
                params[6] = 550
                params[7] = 580  # SI High: Wavelength (nm)

            else:
                params[0] = 500  # Sum Low:  Wavelength (nm)
                params[1] = 800  # Sum High: Wavelength (nm)
                params[2] = 510  # Donor Low:  Wavelength (nm)
                params[3] = 530  # Donor High: Wavelength (nm)
                # Acceptor Low:  Wavelength (nm) 590 previously 560
                params[4] = 590
                # Acceptor High: Wavelength (nm)610 previously 590
                params[5] = 610
                params[6] = 510  # SI Low:  Wavelength (nm)
                params[7] = 540  # SI High: Wavelength (nm)

        self.params = params

        # Find the index position of the nearest points on x-axis to the selected params
        xindex = np.abs(np.floor(self.abscissa) -
                        params[:, np.newaxis]).argmin(axis=1)

        self.fit_range = np.arange(xindex[0], xindex[1]+1)
        self.low_range = np.arange(xindex[2], xindex[3]+1)
        self.high_range = np.arange(xindex[4], xindex[5]+1)
        self.si_range = np.arange(xindex[6], xindex[7]+1)
        self.si_filter = si_filter

        plate_layouts = {1: np.sort(np.concatenate([range(0, 384, 24), range(1, 384, 24)])),
                         2: np.sort(np.concatenate([range(0, 1536, 48), range(1, 1536, 48),
                                                    range(2, 1536, 48), range(
                                                        3, 1536, 48),
                                                    range(44, 1536, 48), range(
                                                        45, 1536, 48),
                                                    range(46, 1536, 48), range(47, 1536, 48)])),
                         3: np.sort(np.concatenate([range(0, 1536, 48), range(1, 1536, 48),
                                                    range(22, 1536, 48), range(
                                                        23, 1536, 48),
                                                    range(24, 1536, 48), range(
                                                        25, 1536, 48),
                                                    range(46, 1536, 48), range(47, 1536, 48)]))
                         }

        if isinstance(plate_format, int):
            self.ctrl_wells = plate_layouts[plate_format]
        elif isinstance(plate_format, list):
            self.ctrl_wells = plate_format
        else:
            raise TypeError('plate_format not of correct type (int or list)')

        # Normalization of data
        # handle div 0 issue when data is not present (i.e. all zeros)
        integral = np.trapz(self.ordinate, axis=0)
        self.ordinate = np.divide(self.ordinate, integral, out=np.zeros_like(
            self.ordinate), where=integral != 0)
#         self.ordinate = self.ordinate/np.trapz(self.ordinate,axis = 0)

        self.si_solver()

        # Peak Calculation
        # THIS CAN BE A LOT BETTER
        self.peak = np.max(self.ordinate[self.fit_range, :], axis=0)
        self.peakLo = np.max(self.ordinate[self.low_range, :], axis=0)
        self.peakHi = np.max(self.ordinate[self.high_range, :], axis=0)

        # Intensity Calculation
        self.intensity = np.sum(self.ordinate[self.fit_range, :], axis=0)
        self.intensityLo = np.sum(self.ordinate[self.low_range, :], axis=0)
        self.intensityHi = np.sum(self.ordinate[self.high_range, :], axis=0)

        # Ratio Calculation
        with np.errstate(divide='ignore', invalid='ignore'):
            self.ratio = self.intensityHi/self.intensityLo

        # Moment Calculation
        with np.errstate(divide='ignore', invalid='ignore'):
            self.moment = np.sum(self.ordinate[self.fit_range, :] *
                                 self.abscissa[self.fit_range, np.newaxis],
                                 axis=0)/np.sum(self.ordinate[self.fit_range, :], axis=0)

    def si_solver(self):
        # data object,range to compute SI over,control well indicies,
        # percentage of wells to exlude (extremes)
        # see https://drive.google.com/file/d/0B0azuOg8OYxbanBsYXduX0Y5c3M/view for equation

        control_data = self.ordinate[:, self.ctrl_wells][self.si_range, :]
        experiment = self.ordinate[self.si_range, :]

        # Number of wells to drop from each end of extremes

        si_cutoff = int(np.round(self.si_filter*len(self.ctrl_wells)))

        # Determine indicies of summed wells (over range of interest) to find extrema
        idx_sorted = np.argsort(np.sum(control_data, axis=0))

        # Determine the average control spectrum over all the control wells
        if si_cutoff > 0:
            control_mean = np.nanmean(
                control_data[:, idx_sorted[si_cutoff:-si_cutoff]], axis=1)
        else:
            control_mean = np.nanmean(control_data, axis=1)

        with np.errstate(divide='ignore', invalid='ignore'):
            self.si = 1 - (np.sum(control_mean[:, np.newaxis]*experiment, axis=0) /
                           np.sqrt(np.sum(experiment**2, axis=0)*np.sum(control_mean**2)))

    def fit(self, basis, K=0.05, Q=0.83, idxs=None):
        """
        basis: input the filename with .txt extension ('basis.txt')
        of one of the basis sets in the src/basisSets folder.
        Or add your own, following the same column based format.

        K: Equalibrium Constant
        Q: Quantum Yeild

        Examples:
        eGFP-TagRFP (Default) K = 0.05, Q = 0383
        eCFP-mCitrine K = 0.12, Q = 0.37
        mCerulean-mVenus k = 0.10, Q = 0.46
        """

        try:
            # Load Basis Function
            self.basis = np.loadtxt(os.path.join(
                os.getcwd(), 'src', 'basisSets', basis))
        except FileNotFoundError:
            print('Basis set not found.\n')
#             print('Load basis sets in '+
#                   os.path.join(os.getcwd(),'src','basisSets')+'\n')
#             print('\nAvailable Basis Sets:\n')
#             print(os.listdir(os.path.join(os.getcwd(),'src','basisSets')))
            self.fitratio = np.nan

            return self

        self.ncomp = len(self.basis[0, :])

        # Fit the Data
        self.coeff = np.zeros((self.ncomp, self.metadata['data_columns']))
        self.coeffnorm = np.zeros((self.ncomp, self.metadata['data_columns']))

        self.fit = np.zeros(
            (self.metadata['data_rows'], self.metadata['data_columns']))
        self.fitratio = np.zeros(self.metadata['data_columns'])
        self.fret = np.zeros(self.metadata['data_columns'])

        ######
        # Fit Options
        # Set Inequality A*x <= B (Use values where shouldn't be an issue)
        # A = [1, 1, 1, 1]
        # B = 100
        # Lower and Upper Bounds for the Components
        lb = [0, 0, 0, 0]  # Donor, Acceptor, HEK, Water (Lower Bounds)
        # Donor, Acceptor, Hek, Water (Upper Bounds)
        ub = [np.inf, np.inf, np.inf, np.inf]
        #######

        for idx in range(self.metadata['data_columns']) if idxs is None else idxs:

            # don't fit if it was an empty well
            if ~np.isnan(self.ordinate[:, idx]).all():

                self.coeff[:, idx] = lsq_linear(self.basis[self.fit_range, :],
                                                self.ordinate[self.fit_range, idx],
                                                bounds=(lb, ub), method='bvls').x.round(decimals=10)

            componentSpectra = self.basis*self.coeff[:, idx]
            self.fit[:, idx] = np.sum(componentSpectra, axis=1)

            # Generate coeff as mole fractions
            sumfit = np.sum(self.fit[:, idx])
            sumcomp = np.sum(componentSpectra, axis=0)
            with np.errstate(divide='ignore', invalid='ignore'):
                self.coeffnorm[:, idx] = sumcomp/sumfit*100

        # Calculate Accpetor/Donor Ratio
        acceptor = np.sum(self.basis[:, 1, np.newaxis]
                          * self.coeff[1, :], axis=0)
        donor = np.sum(self.basis[:, 0, np.newaxis]*self.coeff[0, :], axis=0)
        self.fitratio = np.divide(
            acceptor, donor, out=np.zeros_like(acceptor), where=donor != 0)
        self.fret = (Q*self.fitratio - K)/(1 + Q*self.fitratio)

        if self.kwargs.get('save', False):
            np.savez(os.path.join('data', 'processed',
                     os.path.basename(self.path).split('.')[0]+'.npz'),
                     x=self.abscissa[self.fit_range],
                     y=self.ordinate[self.fit_range, :],
                     fit=self.fit[self.fit_range])

        return self
