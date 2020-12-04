import pandas as pd
import numpy as np
from statsmodels import robust
import os
import warnings

from src.lifetime import lifetime
from src.spectral import spectral
from src.hts_plate import hts_plate
from src.cutoff_point import cutoff_point


def process_plate(filesubset,control_wells,**kwargs):
    
    platenumber = filesubset.Plate.values[0]
    basis = filesubset.Basis.values[0]
    platedata = hts_plate(platenumber)
    
    iterables = filesubset.columns[~filesubset.columns.isin(['Plate','IRF','Lifetime','Spectral','Basis','Notes'])].values
    
    for item in iterables:
        platedata[item] = filesubset[item].values[0]
    
    #Need to make this generalized for multiple options!!
    
#     construct = filesubset.Construct.values[0]
#     excitation = filesubset.Excitation.values[0]
#     time = filesubset.Time.values[0]
    
    
#     platedata['Construct'] = construct
#     platedata['Time'] = time
#     platedata['Excitation'] = excitation
    
    class Dummy(object): pass
            
    try:
        irffile = os.path.join('data','raw','irf', filesubset.IRF.values[0])
        lifetimefile = os.path.join('data','raw','lifetime',filesubset.Lifetime.values[0])
        lifetimeData = lifetime(lifetimefile,**kwargs).fit(irffile)
    except:
        lifetimeData = Dummy()
        lifetimeData.moment = [np.nan,np.nan]
        lifetimeData.lifetime = np.nan
        lifetimeData.ratio = np.nan
    try:
        spectralfile = os.path.join('data','raw','spectral',filesubset.Spectral.values[0])
        spectralData = spectral(spectralfile, plate_format = list(control_wells), si_filter = 0.25,**kwargs).fit(basis = basis)
    except:
        spectralData = Dummy()
        spectralData.ratio = np.nan
        spectralData.fitratio = np.nan
        spectralData.si = np.nan
                

    sd_range = [3,4,5,7]
    metrics = {'Moment': lifetimeData.moment[0],
               'Lifetime': lifetimeData.lifetime,
               'Ch1/Ch2 ratio': lifetimeData.ratio,
               'Spectralr': spectralData.ratio,
               'SpectralR': spectralData.fitratio}

    for metric,value in metrics.items():

        if metric == 'Ch1/Ch2 ratio':
            platedata[metric] = value
            control_ratio = platedata.iloc[control_wells].median()[metric]
            with np.errstate(divide = 'ignore',invalid = 'ignore'):
                platedata[metric+'%'] = (value - control_ratio)/control_ratio*100   
        else:
            platedata[metric] = value
            platedata['Delta '+metric]= value - np.nanmedian(value)
#             if any(np.isnan(value)):
#                 warnings.warn('NaN detected in plate '+str(platenumber)+', check '+metric+' fits at index'+str(list(np.where(np.isnan(value))[0])))

            for num in sd_range:
                #added screening for null data, which breaks hit flagging
                platedata[str(num)+'SD '+metric] = (platedata['Delta '+metric].abs()>num*robust.mad(platedata.loc[~platedata[metric].isnull(),'Delta '+metric]))*1

    
    platedata['Lifetime FC'] = (platedata['Ch1/Ch2 ratio%'].abs()>=cutoff_point(platedata['Ch1/Ch2 ratio%'].values))*1
    platedata.loc[platedata['Lifetime'].isnull(),'Lifetime FC'] = 1
    
    platedata['SI'] = spectralData.si
    platedata['Spectral FC'] = (platedata['SI'].abs()>cutoff_point(platedata['SI'].values))*1
    platedata.loc[platedata['SI'].isnull(),'Spectral FC'] = 1
    
    #create residual flag
    flip_channels = lifetimeData.abcissa[lifetimeData.irf.argmax()] > 40
    
    np.seterr(divide='ignore', invalid='ignore')
    data = lifetimeData.ordinate[:,0^flip_channels::lifetimeData.metadata['nchannels']]
    data = data/np.trapz(data,axis = 0)
    
    fit = lifetimeData.lifetimesim[:,0^flip_channels::lifetimeData.metadata['nchannels']]
    fit = fit/np.trapz(fit,axis = 0)
    
    residual = np.sqrt(np.mean(((data - fit)**2)[lifetimeData.fit_range], axis=0))
    residual[~np.isfinite(residual)] = 1 #if the fit failed, there will be some occurances of nan due to normalization
    
#     platedata['Residual'] = (residual > cutoff_point(residual, cutoff_limit = 5))*1
    platedata['rmsd'] = residual
    platedata['Residual'] = (residual > cutoff_point(residual, cutoff_limit = 7))*1
    
    return platedata