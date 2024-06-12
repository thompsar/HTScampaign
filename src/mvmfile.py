import numpy as np


class mvmfile:
    """Class that loads and parses .mvm files for lifetime and spectral data
    Parameters
    ----------
    path: Full path to .mvmfile

    Attributes
    ----------
    metadata: (dict) full metadata from file, some portions are explicily saved as attributes
    abscissa: (1D array) x-axis for the file (time (ns) for FLTPR and wavelength (nm) for SUPR)
    ordinate: (2D array) y-axis for the data (data_rows,data_columns)

    """

    def __init__(self, path):
        """Instantiate the object
        Args:
            path (str): Full path to the .mvm file
        """
        self.path = path
        # default file offsets after removing top row as metadata
        self.data_idx = 10
        self.col_offset = 3
        self.well_id_idx = 2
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

        with open(path, 'r') as f:
            self.raw_data = [i.split('\t') for i in f.read().split('\n')]

        self.parse_metadata()
        self.infer_type()
        self.parse_data()

    def parse_metadata(self):

        head_meta = (
            ('instrument_id', int),
            ('data_columns', int),
            ('data_rows', int),
            ('ninterleave', int),
            ('nchannels', int),
            ('nkin', int),
            ('natm', int),
            ('nwtm', int),
            ('nptm', int),
            ('nstm', int),
            ('nxtm', int),
            ('nttm', int),
            ('nplate', int),
        )
        tail_meta = (
            ('InstrumentName', str),
            ('PMTvoltage', int),
            ('Nwells', int),
            ('Nrows', int),
            ('Ncolumns', int),
            ('StepX', int),
            ('StepY', int),
            ('A1X', int),
            ('A1Y', int),
            ('CollectRatio', float),
        )
        self.metadata = {}
        # Parse head_metadata (first row of raw_data)
        head_metadata = self.raw_data[0]

        for idx, [key, type_cast] in enumerate(head_meta):
            self.metadata[key] = type_cast(head_metadata[idx])

        # Parse tail_metadata (last several rows of raw_data, often ragged)
        self.tail_meta_idx = self.metadata['data_rows'] + self.data_idx + 1
        tail_metadata = self.raw_data[self.tail_meta_idx :]
        for endvalues in tail_metadata:
            if len(endvalues) > 1:
                key = endvalues[0]
                values = endvalues[1:]
                self.metadata[key] = values

        for key, type_cast in tail_meta:
            # values of interest in tail_meta are always the first (and only) items in list
            self.metadata[key] = type_cast(self.metadata[key][0])

        # Save some metadata as attributes
        self.nwells = self.metadata['Nwells']
        self.nchannels = self.metadata['nchannels']

    def parse_data(self):
        # drop top row (head_metadata) and tail rows (tail_metadata) to ensure non/ragged array
        # and convert to np_array of type float
        self.raw_data = np.array(self.raw_data[1 : self.tail_meta_idx])
        self.raw_data = self.raw_data.astype(float)

        self.abscissa = self.raw_data[self.data_idx :, 0]
        self.ordinate = self.raw_data[self.data_idx :, self.col_offset :]

        # check to see if dataset is a partial plate, pad with NaN if not an IRF (no well_ids for
        # irf since its a single well with multiple reads)
        if (
            self.metadata['Nwells']
            != self.metadata['data_columns'] // self.metadata['nchannels']
        ) & ('irf' not in self.path.lower()):
            # print('Warning! Partial plate detected, padding empty wells with nan')
            well_ids = (
                np.array(self.raw_data[self.well_id_idx], dtype=int)[self.col_offset :]
                - 1
            )
            full_plate = np.ndarray(
                (self.metadata['data_rows'], self.metadata['Nwells'])
            )
            full_plate[:] = np.nan

            full_plate[:, well_ids] = self.ordinate
            self.ordinate = full_plate

    def infer_type(self):
        filetypes = {
            'NovaFluor': 'Lifetime',
            'ThermoSpec': 'Lifetime',
            'ThermaLife': 'Spectral',
            'SUPRuv': 'Spectral',
        }
        try:
            self.type = filetypes[self.metadata['InstrumentName']]
            if 'irf' in self.path.lower():
                self.type = 'IRF'
        except KeyError:
            print('Unknown Instrument/mvm Type')
            raise
