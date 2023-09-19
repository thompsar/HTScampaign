import multiprocessing as mp
import numpy as np
import pandas as pd
from tqdm.notebook import tqdm
from statsmodels import robust

from src.process_plate import process_plate


def process_screen(files, platemap, control_wells, tool_wells, **kwargs):
    '''
    Loads and processes each plate in a screen utilizing all available cores
    '''
    iterables = files.columns[~files.columns.isin(
        ['IRF', 'Lifetime', 'Spectral', 'Basis', 'Notes'])].values
    plate_loc = np.argwhere(iterables == 'Plate')[0][0]
    platesize = int(platemap.shape[0]/platemap.Plate.max())
    kwargs.update({'platesize': platesize})

    progress = tqdm(total=files.shape[0])

    def update_progress(*a):
        progress.update()

    pool = mp.Pool()
    # BUG If loading stalls out it is because a custom platemap was used
    # without remembering to reset_index which results in the control_wells etc
    #  having negative values after the subtraction below
    results = [pool.apply_async(process_plate,
                                args=(file_subset,
                                      (control_wells[control_wells.Plate == names[plate_loc]].index
                                       ) - (names[plate_loc]-1)*platesize,
                                      (tool_wells[tool_wells.Plate == names[plate_loc]].index
                                       ) - (names[plate_loc]-1)*platesize),
                                kwds=kwargs,
                                callback=update_progress)
               for names, file_subset in files.groupby(list(iterables))]

    solutions = [p.get() for p in results]
    pool.close()
    pool.join()
    progress.close()

    screen = []
    for solution in solutions:
        platenumber = solution.Plate.drop_duplicates().values[0]
        screen.append(platemap[platemap.Plate == platenumber].merge(
            solution, how='outer', on=['Row', 'Col', 'Plate']))
    screen = pd.concat(screen)
    screen.reset_index(inplace=True)

    # NOTE: Compute z-scores for interfering metrics on a screen wide
    # basis per construct/conditon
    # TODO: Does not currently account for tool wells
    if 'Ch1/Ch2 ratio%' in screen.columns:
        for condition, group in screen.groupby(list(iterables[iterables != 'Plate'])):

            screen.loc[group.index, 'Ch1/Ch2 Z'] = (group['Ch1/Ch2 ratio%'] -
                                                    group['Ch1/Ch2 ratio%'].median()) / \
                                                        robust.mad(group['Ch1/Ch2 ratio%'].dropna())

    if 'SI' in screen.columns:
        for condition, group in screen.groupby(list(iterables[iterables != 'Plate'])):
            screen.loc[group.index, 'SI Z'] = (group['SI'] - group['SI'].median()) / \
                                                robust.mad(group['SI'].dropna())
        screen['Hit Flag'] = screen['Delta Lifetime Z']/screen['SI Z']

    return screen
