import pandas as pd
import numpy as np

def hit_summary(df,iterables,metric = 'Lifetime', cutoff = 5 ,exclude = ['DMSO','EMPTY','H20']):
    sd_range = [3,4,5,7]
    flag = {'Lifetime': 'Lifetime FC', 'Spectralr': 'Spectral FC', 'SpectralR': 'Spectral FC'}
    conditions = list(iterables[iterables != 'Plate'])
    
    #First get all the hits
    masks = [df['3SD '+metric] == 1, 
             df[flag[metric]] != 1, 
             ~df.Compound.isin(exclude)]
    mask = np.logical_and.reduce(masks)

    hitlist = df[mask].Compound.drop_duplicates().values
    hitsummary = df[df.Compound.isin(hitlist)]

    
    if isinstance(cutoff,list):
        pins = len(cutoff)
        rows = df.Row.drop_duplicates().values
        pinRows = rows.reshape(pins,int(rows.shape[0]/pins))
        
        for pin,pinRow in enumerate(pinRows):
            loc = hitsummary.Row.isin(pinRow)
            hitsummary.loc[loc,'Hit'] = hitsummary.loc[loc,str(cutoff[pin])+'SD '+metric] - hitsummary.loc[loc,flag[metric]]
            
            
    else:
        hitsummary['Hit'] = hitsummary[str(cutoff)+'SD '+metric] - hitsummary[flag[metric]]
    
    hitsummary.loc[hitsummary['Hit'] < 0,'Hit'] = 0
    hitsummary['Hit'] = hitsummary['Hit'].astype(int)
            

    table_cols = ['Compound']+[str(sd)+'SD '+metric for sd in sd_range]+[flag[metric],'Hit'] + conditions
    hitsummary = hitsummary[table_cols]
    hitsummary = hitsummary.groupby(['Compound']+conditions).sum()
        
    
    return hitsummary