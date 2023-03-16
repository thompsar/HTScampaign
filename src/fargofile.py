import numpy as np


class fargofile:
    """Class that loads and parses .csv files from fargoland for lifetime data
        Parameters
        ----------
        path: Full path to .csv file

        Attributes
        ----------
        abcissa: (1D array) x-axis for the file (time (ns))
        ordinate: (2D array) y-axis for the data (data_rows,data_columns)

    """

    def __init__(self, path):
        """Instantiate the object
        Args:
            path (str): Full path to the .fargo file
        """
        # default file offsets after removing top row as metadata
        self.path = path
        self.metadata = {}

        with open(path, 'r') as f:
            raw_data = [i.split(',') for i in f.read().split('\n')]
        self.infer_type()
        self.parse_data(raw_data)
        self.baseline_correct()
        self.create_metadata()

    def parse_data(self, raw_data):
        """
        column 0: time
        column 1: irf
        column 2: reserved, whatever that means
        column 3 to -1: data
        """
        data = raw_data[1:-1]  # remove header
        self.abcissa = np.array([i[0] for i in data], dtype=float)
        # unclear if all data always has an irf column, if so why collect irf?
        # self.irf = np.array([i[1] for i in data], dtype=float)
        self.ordinate = np.array([i[3:-1] for i in data], dtype=float)

    def baseline_correct(self, bckg_start=0, bckg_end=80):
        self.ordinate = self.ordinate - np.mean(self.ordinate[bckg_start:bckg_end, :], axis=0)

    def infer_type(self):
        try:
            if 'irf' in self.path.lower():
                self.type = 'IRF'
            else:
                self.type = 'Lifetime'
        except KeyError:
            print('Unknown Type')
            raise

    def create_metadata(self):
        self.metadata['Nwells'] = self.ordinate.shape[1]
        self.metadata['nchannels'] = 1
