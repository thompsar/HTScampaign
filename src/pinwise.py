import numpy as np
from src.cutoff_point import cutoff_point
from statsmodels import robust


def pinwise(dataframe, iterables, metric='Lifetime', control='median', pins=8, copy=True):
    '''
    df: main dataframe (i.e. screen df from Screen_Analysis)
    iterables: list of columns to separate by (Plate, Construct, Date, etc.)
    metric: Either 'Lifetime' or 'SpectralR' or 'Spectralr'
    control: Either 'median' or 'DMSO' for computing delta metric parameters
    pins: number of pins in liquid dispensing cassette
    copy: Set to false if you want to act on original dataframe, true preserves
          (save return value to new variable)
    '''

    if copy:
        # Preseve original df
        df = dataframe.copy()

    rows = df.Row.drop_duplicates().values
    pinRows = rows.reshape(pins, int(rows.shape[0]/pins))

    # behold the inelegance!!
    for name, group in df.groupby(list(iterables)):
        for pinRow in pinRows:
            pindex = group[group.Row.isin(pinRow)].index
            values = group.loc[pindex, metric]

            if control == 'median':
                df.loc[pindex, 'Delta ' + metric] = values - \
                    np.nanmedian(values)

            elif control == 'DMSO':
                ctrl = group.loc[group.Row.isin(pinRow) & (
                    group.Compound.isin(['DMSO', 'H20'])), metric]
                df.loc[pindex, 'Delta ' + metric] = values - np.nanmedian(ctrl)

            if metric == 'Lifetime':
                # Ch1/Ch2 ratio
                ctrl = group[group.Row.isin(pinRow) & (
                    group.Compound.isin(['DMSO', 'H20']))].index
                control_ratio = group.loc[ctrl, 'Ch1/Ch2 ratio'].median()
                df.loc[pindex, 'Ch1/Ch2 ratio%'] = (
                    group.loc[pindex, 'Ch1/Ch2 ratio'].values - control_ratio)/control_ratio*100
                df.loc[pindex, 'Lifetime FC'] = (group.loc[pindex, 'Ch1/Ch2 ratio%'].abs(
                ).values >= cutoff_point(group.loc[pindex, 'Ch1/Ch2 ratio%'].values))*1

            elif (metric == 'Spectralr') or (metric == 'SpectralR'):
                # SI
                df.loc[pindex, 'Spectral FC'] = (
                    group.loc[pindex, 'SI'].abs() > cutoff_point(group.loc[pindex, 'SI'].values))*1

            sd_range = [3, 4, 5, 7]
            for num in sd_range:
                df.loc[pindex, str(num)+'SD ' + metric] = (group.loc[pindex, 'Delta ' + metric].abs(
                ) > num * robust.mad(group.loc[pindex, 'Delta ' + metric].values))*1

    return df
