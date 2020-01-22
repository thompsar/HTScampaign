import pandas as pd
import numpy as np
from statsmodels import robust
import os

from src.lifetime import lifetime
from src.spectral import spectral
from src.hts_plate import hts_plate
from src.cutoff_point import cutoff_point


def process_plate(filesubset,dmso_wells):
    
    basis = filesubset.Basis.values[0]
    
    platenumber = filesubset.Plate.values[0]
    construct = filesubset.Construct.values[0]
    
    platedata = hts_plate(platenumber)
    platedata['Construct'] = construct
    
    class Dummy(object): pass
            
    try:
        irffile = os.path.join('data','raw','irf', filesubset.IRF.values[0])
        lifetimefile = os.path.join('data','raw','lifetime',filesubset.Lifetime.values[0])
        lifetimeData = lifetime(lifetimefile).fit(irffile)
    except:
        lifetimeData = Dummy()
        lifetimeData.moment = [np.nan,np.nan]
        lifetimeData.lifetime = np.nan
        lifetimeData.ratio = np.nan
    try:
        spectralfile = os.path.join('data','raw','spectral',filesubset.Spectral.values[0])
        spectralData = spectral(spectralfile, plate_format = list(dmso_wells), si_filter = 0.25).fit(basis = basis)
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
            dmso_ratio = platedata.iloc[dmso_wells].median()[metric]
            platedata[metric+'%'] = (value - dmso_ratio)/dmso_ratio*100   
        else:
            platedata[metric] = value
            platedata['Delta '+metric]= value - np.median(value)

            for num in sd_range:
                platedata[str(num)+'SD '+metric] = (platedata['Delta '+metric].abs()>num*robust.mad(platedata['Delta '+metric]))*1

    platedata['SI'] = spectralData.si
    platedata['Lifetime FP'] = (platedata['Ch1/Ch2 ratio%'].abs()>=cutoff_point(platedata['Ch1/Ch2 ratio%'].values))*1
    platedata['Spectral FP'] = (platedata['SI'].abs()>cutoff_point(platedata['SI'].values))*1
    
    return platedata