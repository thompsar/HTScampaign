import warnings
import numpy as np
from statsmodels import robust
import os

from src.lifetime import lifetime
from src.spectral import spectral
from src.hts_plate import hts_plate
from src.cutoff_point import cutoff_point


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
        lifetimeData = lifetime(lifetimefile, **kwargs).fit(irffile)
        platedata['Peak'] = lifetimeData.peak

        metrics.update({'Moment': lifetimeData.moment,
                        'Lifetime': lifetimeData.lifetime,
                        'Ch1/Ch2 ratio': lifetimeData.ratio,
                        'Qshift': lifetimeData.qshifts})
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
        else:
            platedata[metric] = value
            # Exclude tool compounds from median/mad computations
            tools = platedata.index.isin(tool_wells)
            plate_median = platedata.loc[~tools, metric].median()
            plate_mad = robust.mad(platedata.loc[~tools, metric].dropna())

            platedata.loc[:, 'Delta '+metric] = value - plate_median

            platedata.loc[:, 'Delta '+metric +
                          ' Z'] = (value - plate_median)/plate_mad

    if 'Lifetime' in metrics:
        # create residual flag
        np.seterr(divide='ignore', invalid='ignore')
        data = lifetimeData.ordinate
        data = data[:, lifetimeData.primary_channel::lifetimeData.metadata['nchannels']]
        data = data/np.trapz(data, axis=0)

        fit = lifetimeData.lifetimesim
        fit = fit/np.trapz(fit, axis=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            residual = np.sqrt(
                np.nanmean(((data - fit)**2)[lifetimeData.fit_range], axis=0))
            # if the fit failed, there will be some occurances of nan due to normalization
        residual[~np.isfinite(residual)] = 1

        platedata['rmsd'] = residual
        nrmsd = (residual - np.nanmedian(residual))/np.nanmedian(residual)
        platedata['nRMSD'] = nrmsd
        __, center, wing_edge = cutoff_point(
            nrmsd[~np.isnan(lifetimeData.lifetime)], cutoff_limit=7)
        platedata['Residual'] = (np.abs(nrmsd-center) >= wing_edge)*1

    if 'Spectralr' in metrics:
        platedata['SI'] = spectralData.si

    return platedata
