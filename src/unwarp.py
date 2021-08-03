import pandas as pd
import numpy as np
from statsmodels import robust

def unwarp(df):
    platedata = df.copy()
    platedata = platedata.reset_index()
    
    sd_range = [3,4,5,7]
    ncols = platedata.Col.max()
    nrows = platedata.Row.drop_duplicates().size

    scan_order = np.array([np.arange(i*ncols,(i+1)*ncols)[::(-1)**i] for i in range(nrows)]).flatten()

    metrics = np.array(['Moment','Lifetime','Spectralr','SpectralR'])
    metrics = metrics[np.isin(metrics,df.columns)]

    for metric in metrics:
        values = platedata.loc[scan_order,metric]
        medians = values.rolling(window = ncols//2,center=True,min_periods = 1).median()
        platedata.loc[scan_order,'Delta '+metric]= values.values - medians.values
        
        df.loc[:,'Delta ' + metric] = platedata.loc[:,'Delta ' + metric].values

        for num in sd_range:
            #added screening for null data, which breaks hit flagging
            platedata[str(num)+'SD '+metric] = (platedata['Delta '+metric].abs()>num*robust.mad(platedata.loc[~platedata[metric].isnull(),'Delta '+metric]))*1
            df.loc[:,str(num)+'SD '+metric] =  platedata[str(num)+'SD '+metric].values
    return df