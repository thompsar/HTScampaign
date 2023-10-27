import pandas as pd
import numpy as np
import warnings


def compute_cvs(
    df, iterables, metric='Lifetime', control='DMSO', pinwise=False, pins=8
):
    '''
    Computes %CV either for the whole plate (pinwise=False) or on a pin-by-pin basis
    (pinwise=True) and returns a df of cvs and the df with a new %cv column for later
    filtering
    '''
    if not isinstance(control, list):
        control = [control]

    if df[df.Compound == 'DMSO'].shape[0] == 0:
        warnings.warn("DMSO not found on plate, CVs not computed")
        return pd.DataFrame([]), df

    rows = df.Row.drop_duplicates().values
    ncols = df.Col.drop_duplicates().values.shape[0]

    if pinwise:
        pinRows = rows.reshape(pins, int(rows.shape[0] / pins))

        pincv = []
        for pin, pinRow in enumerate(pinRows, start=1):
            cvs = (
                df[(df.Compound == 'DMSO') & df.Row.isin(pinRow)]
                .groupby(list(iterables))[metric]
                .agg([np.mean, np.std])
            )
            cvs['%CV'] = cvs['std'] / cvs['mean'] * 100
            cvs['Pin'] = pin
            pincv.append(cvs)
        pincv = pd.concat(pincv)
        cvs = pincv.pivot_table(values=['%CV'], index=list(iterables), columns='Pin')

        df['%CV'] = np.repeat(cvs.values, pinRows.shape[1] * ncols, axis=1).flatten()

    else:
        cvs = (
            df[df.Compound.isin(control)]
            .groupby(list(iterables))[metric]
            .agg([np.mean, np.std])
        )
        cvs['%CV'] = cvs['std'] / cvs['mean'] * 100
        cvs = cvs.pivot_table(values=['%CV'], index=list(iterables))

        df['%CV'] = np.repeat(cvs.values, rows.shape[0] * ncols, axis=1).flatten()

    return cvs, df
