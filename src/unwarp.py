import numpy as np
from statsmodels import robust


def unwarp(df):
    '''
    Performs a rolling median correction on key metrics
    Delta XXX values are computed by the rolling median value
    Original metrics also have the median subtracted and the plate wide
    DMSO median value added back (e.g. to rescale Lifetime for computing FRET)

    Note: Does not currently account for tool compounds being present in some wells
    Until I can figure out a clean way to exclude them from the rolling median
    '''

    # NOTE: Does not currently account for tool compounds being present in some wells
    platedata = df.copy()
    platedata = platedata.reset_index()

    ncols = platedata.Col.max()
    nrows = platedata.Row.drop_duplicates().size

    scan_order = np.array([np.arange(i*ncols, (i+1)*ncols)[::(-1)**i]
                           for i in range(nrows)]).flatten()

    metrics = np.array(['Moment', 'Lifetime', 'Spectralr', 'SpectralR'])
    metrics = metrics[np.isin(metrics, df.columns)]

    for metric in metrics:
        values = platedata.loc[scan_order, metric]
        medians = values.rolling(
            window=ncols//2, center=True, min_periods=1).median()
        dmso_medians = medians.loc[platedata[platedata.Compound == 'DMSO'].index]

        # Recompute Detlta metric values
        platedata.loc[scan_order, 'Delta ' +
                      metric] = values.values - medians.values
        # Rescale metric values based on DMSO median values
        platedata.loc[scan_order, metric] = (
            values.values - medians.values)+dmso_medians.median()

        # Compute Z-scores
        plate_mad = robust.mad(platedata['Delta ' + metric].dropna())
        # Don't need to compute median for z-score since it is zero for Delta values
        platedata.loc[:, 'Delta ' + metric +
                      ' Z'] = platedata['Delta ' + metric]/plate_mad

        # Save results back to original df
        df.loc[:, 'Delta ' + metric] = platedata.loc[:, 'Delta ' + metric].values
        df.loc[:, 'Delta ' + metric + ' Z'] = platedata.loc[:,
                                                            'Delta ' + metric + ' Z'].values
        df.loc[:, metric] = platedata.loc[:, metric].values

    return df
