import os
import glob
import pandas as pd
import numpy as np
import re

def file_names(paths):
        return [os.path.basename(file) for file in paths]
    
def file_parts(file):
    return re.split('_|-',os.path.splitext(file)[0])
    
def file_parse(files,constructloc,plateloc,keepdigits):
    parsed_files = [['_'.join([file_parts(file)[i] for i in constructloc]), ##Construct name
                     int(file_parts(file)[plateloc][keepdigits:]), ##Plate number
                     file] for file in file_names(files)] ##File name
    return parsed_files


def load_files(irfrepeat,constructloc,plateloc,keepdigits):
    parameters = [constructloc,plateloc,keepdigits]
    irffiles = np.sort(glob.glob(os.path.join('data','raw','irf','*')))
    irffiles = np.concatenate([[file]*irfrepeat[idx] for idx,file in enumerate(irffiles)])
    
    lifetimefiles = np.sort(glob.glob(os.path.join('data','raw','lifetime','*')))
    spectralfiles = np.sort(glob.glob(os.path.join('data','raw','spectral','*')))
    
    irfs = pd.DataFrame(zip(range(1,len(irffiles)+1),file_names(irffiles)), columns= ['Plate', 'IRF']) 
    life = pd.DataFrame(file_parse(lifetimefiles,*parameters), columns = ['Construct', 'Plate', 'Lifetime'])
    spec = pd.DataFrame(file_parse(spectralfiles,*parameters), columns = ['Construct', 'Plate', 'Spectral'])
    
    files = pd.merge(life,spec,how='outer',on = ['Construct','Plate'])
    files = pd.merge(irfs,files, how='inner', on = ['Plate'])
    
    return files