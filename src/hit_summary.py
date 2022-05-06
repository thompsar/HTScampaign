import numpy as np


def hit_summary(df, iterables, metric='Delta Lifetime', cutoff=5,
                fc_cutoff=5, CVcutoff=20, exclude=['DMSO', 'EMPTY', 'H20']):

    flag = {'Delta Lifetime': 'Ch1/Ch2 Z',
            'Delta Spectralr': 'SI Z',
            'Delta SpectralR': 'SI Z'}
    conditions = list(iterables[iterables != 'Plate'])

    # First get all the hits (3SD and above)
    masks = [df[metric + ' Z'].abs() > 3,
             ~df.Compound.isin(exclude),
             df['%CV'] < CVcutoff]
    mask = np.logical_and.reduce(masks)

    hitlist = df[mask].Compound.drop_duplicates().values
    hitsummary = df[df.Compound.isin(hitlist)]

    if isinstance(cutoff, list):
        pins = len(cutoff)
        rows = df.Row.drop_duplicates().values
        pinRows = rows.reshape(pins, int(rows.shape[0]/pins))

        for pin, pinRow in enumerate(pinRows):
            loc = hitsummary.Row.isin(pinRow)
            hitsummary.loc[loc, 'Hit'] = ((hitsummary.loc[loc, metric+' Z'].abs(
            ) > cutoff[pin]) * 1)-((hitsummary.loc[loc, flag[metric]].abs() > fc_cutoff)*1)

    else:
        hitsummary['Hit'] = ((hitsummary[metric+' Z'].abs() > cutoff)
                             * 1)-((hitsummary[flag[metric]].abs() > fc_cutoff)*1)

    hitsummary.loc[hitsummary['Hit'] < 0, 'Hit'] = 0
    hitsummary['Hit'] = hitsummary['Hit'].astype(int)

    table_cols = ['Compound']+[metric + ' Z']+[
        flag[metric], 'Hit'] + conditions
    hitsummary = hitsummary[table_cols]
    hitsummary = hitsummary.groupby(['Compound']+conditions).sum()

    return hitsummary
