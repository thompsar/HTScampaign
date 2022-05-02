import pandas as pd
import numpy as np


def hts_plate(plateno=1, platesize=1536):
    rows = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    rows = [x for x in rows]
    rows = rows + ['AA', 'AB', 'AC', 'AD', 'AE', 'AF']

    if platesize == 1536:
        labels = np.array([[rows[i//48], (i % 48)+1]
                           for i in range(1536)], dtype='object')

    elif platesize == 384:
        labels = np.array([[rows[i//24], (i % 24)+1]
                           for i in range(384)], dtype='object')

    col_names = ['Plate', 'Row', 'Col']
    plate = pd.DataFrame(np.transpose([[plateno]*platesize,  # plate number
                                       labels[:, 0],  # row labels
                                       labels[:, 1]]),  # col labels
                         columns=col_names)
    return plate
