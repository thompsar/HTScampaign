import numpy as np
from statsmodels import robust
import os

from src.lifetime import lifetime
from src.spectral import spectral
from src.hts_plate import hts_plate


def process_plate(file_subset, control_wells, tool_wells, **kwargs):
    '''
    Loads plate datasets, fits according to file type and creates results dataframe

    Parameters:
        filesubset(pandas df): dataframe of irf,lifetime and spectral filenames
        control_wells(pandas index array): location of control wells (DMSO etc)
        kwargs: {'save': True} passed to fit functions if it is desired to save raw data/fits
    '''

    platenumber = file_subset.Plate.values[0]
    basis = file_subset.Basis.values[0]
    platedata = hts_plate(platenumber, platesize=kwargs.get('platesize', 1536))

    # find the user added columns ie the iterables (construct, date, pH etc.)
    standard_columns = ['Plate', 'IRF',
                        'Lifetime', 'Spectral', 'Basis', 'Notes']
    iterables = file_subset.columns[~file_subset.columns.isin(
        standard_columns)].values

    for item in iterables:
        platedata[item] = file_subset[item].values[0]

    metrics = {}
    try:
        irffile = os.path.join('data', 'raw', 'irf', file_subset.IRF.values[0])
        lifetimefile = os.path.join(
            'data', 'raw', 'lifetime', file_subset.Lifetime.values[0])
        lifetimeData = lifetime(lifetimefile, **kwargs)
        if kwargs.get('qshift') == 'DMSO':
            global_masks = np.full(platedata.shape[0], False)
            global_masks[control_wells] = True
            try:
                lifetimeData = lifetimeData.fit(irffile,
                                                ncomponents=kwargs.get(
                                                    'ncomponents', 1),
                                                method=kwargs.get('method', 'lm'),
                                                qshift=True,
                                                scatter=kwargs.get('scatter', False),
                                                global_masks=global_masks)
                qshift = lifetimeData.qshifts[global_masks][0]
            except Exception as e:
                print(e)
            try:
                lifetimeData = lifetime(lifetimefile, **kwargs)
                lifetimeData = lifetimeData.fit(irffile,
                                                ncomponents=kwargs.get(
                                                    'ncomponents', 1),
                                                method=kwargs.get('method', 'lm'),
                                                qshift=qshift,
                                                scatter=kwargs.get('scatter', False))
            except Exception as e:
                print(e)
        else:
            lifetimeData = lifetimeData.fit(irffile,
                                            ncomponents=kwargs.get(
                                                'ncomponents', 1),
                                            method=kwargs.get('method', 'lm'),
                                            qshift=kwargs.get('qshift', True),
                                            scatter=kwargs.get('scatter', False))
        platedata['Peak'] = lifetimeData.peak

        metrics.update({'Moment': lifetimeData.moment,
                        'Lifetime': lifetimeData.lifetime,
                        'Ch1/Ch2 ratio': lifetimeData.ratio,
                        'Qshift': lifetimeData.qshifts,
                        'Scatter': lifetimeData.scatters})

    except FileNotFoundError:
        pass

    try:
        spectralfile = os.path.join(
            'data', 'raw', 'spectral', file_subset.Spectral.values[0])
        spectralData = spectral(spectralfile, plate_format=list(control_wells),
                                si_filter=0.25, **kwargs).fit(basis=basis)

        metrics.update({'Spectralr': spectralData.ratio,
                        'SpectralR': spectralData.fitratio})
    except FileNotFoundError:
        pass

    for metric, value in metrics.items():

        if metric == 'Ch1/Ch2 ratio':
            platedata[metric] = value
            control_ratio = platedata.loc[control_wells, metric].median()
            with np.errstate(divide='ignore', invalid='ignore'):
                platedata[metric+'%'] = (value -
                                         control_ratio)/control_ratio*100
            # Note Ch1/Ch2 Z is computed screen wide in process_screen.py
        else:
            platedata[metric] = value
            # Exclude tool compounds from median/mad computations
            tools = platedata.index.isin(tool_wells)
            plate_median = platedata.loc[~tools, metric].median()

            plate_mad = robust.mad(platedata.loc[~tools, metric].dropna())

            if (metric == 'Qshift') and (kwargs.get('qshift') is not True):
                continue
            if (metric == 'Scatter') and (kwargs.get('scatter') is not True):
                continue
            delta_label = 'Delta '+metric
            platedata.loc[:, delta_label] = value - plate_median
            zscore_label = delta_label+' Z'
            platedata.loc[:, zscore_label] = (value - plate_median)/plate_mad

    if 'Spectralr' in metrics:
        platedata['SI'] = spectralData.si
        # Note SI Z is computed screen wide in process_screen.py

    return platedata
