import numpy as np
from scipy.signal import lfilter
from scipy.optimize import minimize


class mvmfile():
    """Class that loads and parses .mvm files for lifetime and spectral data
        Parameters
        ----------
        path: Full path to .mvmfile
        
        Attributes
        ----------
        metadata: (dict) full metadata from file, some portions are explicily saved as attributes
        abcissa: (1D array) the x-axis for the file (time (ns) for FLTPR and wavelength (nm) for SUPR)
        ordinate: (2D array) the y-axis for the data (data_rows,data_columns)
        
    """

    def __init__(self, path):
        """Instantiate the object
        Args:
            path (str): Full path to the .mvm file
        """
        # default file offsets
        self.row_offset = 11
        self.col_offset = 3

        self.path = path
        self.metadata = {}

        with open(path, 'r') as f:
            self.raw_data = [i.split('\t') for i in f.read().split('\n')]

        self.parse_metadata()
        self.infer_type()
        self.parse_data()

    def parse_metadata(self):

        head_meta = (('instrument_id', int), ('data_columns', int), ('data_rows', int),
                     ('ninterleave', int), ('nchannels', int), ('nkin', int),
                     ('natm', int), ('nwtm', int), ('nptm', int),
                     ('nstm', int), ('nxtm', int), ('nttm', int),
                     ('nplate', int))
        tail_meta = (('InstrumentName', str), ('PMTvoltage', int), ('Nwells', int), ('Nrows', int),
                     ('Ncolumns', int), ('StepX', int), ('StepY', int), ('A1X', int),
                     ('A1Y', int), ('CollectRatio', float))

        for idx, [key, type_cast] in enumerate(head_meta):
            self.metadata[key] = type_cast(self.raw_data[0][idx])

        # Unclear if/when this ever happens, so this block remains untested, currently just throws derror.
        # self.row_offset2 = 0
        if self.metadata['data_columns'] < 10:
            print(self.path, 'less than 10 col')
            # raise ValueError('data_columns is less than 10!! see legacy code for what to do')
        #             self.row_offset = self.row_offset-1
        #             self.row_offset2 += 1
        #             self.raw_data[0] = self.raw_data[0][13:]

        for endvalues in self.raw_data[self.metadata['data_rows'] + self.row_offset:]:
            if len(endvalues) > 1:
                key = endvalues[0]
                values = endvalues[1:]
                self.metadata[key] = values

        for key, type_cast in tail_meta:
            # values of interest in tail_meta are always the first (and only) items in list
            self.metadata[key] = type_cast(self.metadata[key][0])

        self.metadata['well_indices'] = list(set([int(i) - 1 for i in self.raw_data[3][3:]]))
        self.metadata['well_np_indices'] = [(i // self.metadata['Ncolumns'], i % self.metadata['Ncolumns']) for i in
                                            self.metadata['well_indices']]

    def parse_data(self):

        nrows = self.metadata['data_rows'] + self.row_offset
        ncols = self.metadata['data_columns'] + self.col_offset
        # trim off the tail metadata so we can convert to np.array
        data = self.raw_data[:nrows]
        data = np.array(data).astype(float)

        self.raw_data = data.reshape(nrows, ncols)
        self.abcissa = self.raw_data[self.row_offset:, 0]
        self.ordinate = self.raw_data[self.row_offset:, self.col_offset:ncols]

    def as_wells(self):
        """
        ordinate data indexed by well, channel, scan

        Returns:
            (array): ordinate[well index][channel][scan][values]
        """

        return self.ordinate.T.reshape(
            (self.metadata['nstm'], self.metadata['nchannels'], self.metadata['nkin'], self.metadata['data_rows']))

    def infer_type(self):
        filetypes = {'ThermoSpec': 'Lifetime', 'ThermaLife': 'Spectral', 'SUPRuv': 'Spectral'}
        try:
            self.type = filetypes[self.metadata['InstrumentName']]
        except KeyError:
            print('Unknown Instrument/mvm Type')
            raise
