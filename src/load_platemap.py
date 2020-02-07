import os
import pandas as pd
import glob

def load_platemap():
    """
    Loads a platemap of either .csv or excel type
    Expects 4 columns with headers Plate, Col, Row, Compound
    Where plate is numeric and starts at 1
    returns platemap as pandas dataframe and indicies of DMSO wells.
    Blank entries in CSV are assumed to be DMSO wells.
    """
    platemapdir = os.path.join('data','raw','platemap','*')
                              
    try:
        mapfile = glob.glob(platemapdir)[0]
    except:
        raise ValueError('Platemap not found, please save a platemap .csv or .xlsx in appropriate directory')

    filetype = os.path.splitext(mapfile)[-1]

    
    ##Bring in plate map
    if filetype == '.csv':
        mastermap = pd.read_csv(mapfile, header = 0)
    elif (filetype == '.xlsx') | (filetype == '.xls'):
        mastermap = pd.read_excel(mapfile,header = 0)
    else:
        raise ValueError('Unknonw platemap filetype, use either .csv or .xlsx')

    mastermap.fillna('DMSO',inplace = True)
    mastermap.columns = ['Plate', 'Col', 'Row','Compound']

    dmso_wells = mastermap[(mastermap.Compound == 'DMSO') & (mastermap.Plate == 1)].index
    
    return mastermap, dmso_wells