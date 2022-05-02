import numpy as np
from statsmodels import robust
import os

from src.lifetime import lifetime
from src.spectral import spectral
from src.hts_plate import hts_plate
from src.cutoff_point import cutoff_point


def process_plate(filesubset, control_wells, **kwargs):

    platenumber = filesubset.Plate.values[0]
    basis = filesubset.Basis.values[0]
    platedata = hts_plate(platenumber)

    iterables = filesubset.columns[~filesubset.columns.isin(['Plate', 'IRF', 'Lifetime',
                                                             'Spectral', 'Basis', 'Notes'])].values

    for item in iterables:
        platedata[item] = filesubset[item].values[0]

    metrics = {}
    try:
        irffile = os.path.join('data', 'raw', 'irf', filesubset.IRF.values[0])
        lifetimefile = os.path.join('data', 'raw', 'lifetime', filesubset.Lifetime.values[0])
        lifetimeData = lifetime(lifetimefile, **kwargs).fit(irffile)
        platedata['Peak'] = lifetimeData.peak[0]

        metrics.update({'Moment': lifetimeData.moment[0],
                        'Lifetime': lifetimeData.lifetime,
                        'Ch1/Ch2 ratio': lifetimeData.ratio})
    except:
        pass

    try:
        spectralfile = os.path.join('data', 'raw', 'spectral', filesubset.Spectral.values[0])
        spectralData = spectral(spectralfile, plate_format=list(control_wells),
                                si_filter=0.25, **kwargs).fit(basis=basis)

        metrics.update({'Spectralr': spectralData.ratio,
                        'SpectralR': spectralData.fitratio})
    except:
        pass

# TODO Implement Z-Score instead of SD ranges and flags
    sd_range = [3, 4, 5, 7]

    for metric, value in metrics.items():

        if metric == 'Ch1/Ch2 ratio':
            platedata[metric] = value
            control_ratio = platedata.loc[control_wells, metric].median()
            with np.errstate(divide='ignore', invalid='ignore'):
                platedata[metric+'%'] = (value - control_ratio)/control_ratio*100
        else:
            platedata[metric] = value
            platedata['Delta '+metric] = value - np.nanmedian(value)

            for num in sd_range:
                # added screening for null data, which breaks hit flagging
                platedata[str(num)+'SD '+metric] = (platedata['Delta '+metric].abs() > num*robust.mad(platedata.loc[~platedata[metric].isnull(), 'Delta '+metric]))*1

    if 'Lifetime' in metrics:
        # data are symmetric about a center, non necessarily zero, flag both sides
        try:

            __, center, wing_edge = cutoff_point(platedata['Ch1/Ch2 ratio%'].values)

            platedata['Lifetime FC'] = ((platedata['Ch1/Ch2 ratio%']-center).abs() >= wing_edge)*1
            platedata.loc[platedata['Lifetime'].isnull(), 'Lifetime FC'] = 1
        except TypeError:
            # occurs when single channel data is loaded, therefore ratio is zeros and
            # % computation returns nans therefore make so no channel1/2 flagging occurs
            platedata['Lifetime FC'] = 0

        # create residual flag
        flip_channels = lifetimeData.abcissa[lifetimeData.irf.argmax()] > 40

        np.seterr(divide='ignore', invalid='ignore')
        data = lifetimeData.ordinate[:, 0 ^ flip_channels::lifetimeData.metadata['nchannels']]
        data = data/np.trapz(data, axis=0)

        fit = lifetimeData.lifetimesim[:, 0 ^ flip_channels::lifetimeData.metadata['nchannels']]
        fit = fit/np.trapz(fit, axis=0)

        residual = np.sqrt(np.mean(((data - fit)**2)[lifetimeData.fit_range], axis=0))
        # if the fit failed, there will be some occurances of nan due to normalization
        residual[~np.isfinite(residual)] = 1

        platedata['rmsd'] = residual
        nrmsd = (residual - np.median(residual))/np.median(residual)
        platedata['nRMSD'] = nrmsd
        __, center, wing_edge = cutoff_point(nrmsd, cutoff_limit=7)
        platedata['Residual'] = (np.abs(nrmsd-center) >= wing_edge)*1

    if 'Spectralr' in metrics:

        platedata['SI'] = spectralData.si
        # data are gaussian distributed (enough), but outliers are one sided
#         cutoff,__,__ = cutoff_point(platedata['SI'].values,cutoff_limit = 8)
        cutoff, __, __ = cutoff_point(platedata['SI'].values, kind='elbow')
        platedata['Spectral FC'] = (platedata['SI'].abs() > cutoff)*1
        platedata.loc[platedata['SI'].isnull(), 'Spectral FC'] = 1

    return platedata
