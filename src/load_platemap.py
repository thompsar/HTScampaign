import os
import pandas as pd
import glob


def load_platemap(file, tools=[]):
    """
    Loads a platemap of either .csv or excel type
    Parameters:
        file: name of file in platemaps folder
        tools: list of compounds to be used as tool compounds

    Expect file orgainazation to be 4 columns with headers Plate, Col, Row, Compound
    Where plate is numeric and starts at 1

    Returns: platemap(pandas df) and control_wells(pandas df with plate as col, index where=control)
    Blank entries in CSV are assumed to be DMSO wells.
    """

    try:
        mapfile = glob.glob(os.path.join('data', 'platemaps', file))[0]
    except FileNotFoundError:
        raise FileNotFoundError(
            'Platemap not found, please save a platemap .csv or .xlsx in appropriate directory')

    filetype = os.path.splitext(mapfile)[-1]

    # Bring in plate map
    if filetype == '.csv':
        mastermap = pd.read_csv(mapfile, header=0)
    elif (filetype == '.xlsx') | (filetype == '.xls'):
        mastermap = pd.read_excel(mapfile, header=0)
    else:
        raise ValueError('Unknonw platemap filetype, use either .csv or .xlsx')

    mastermap.fillna('DMSO', inplace=True)
    mastermap.columns = ['Plate', 'Col', 'Row', 'Compound']

    control_wells = mastermap[mastermap.Compound.isin(['DMSO', 'H2O'])][[
        'Plate']]
    tool_wells = mastermap[mastermap.Compound.isin(tools)][['Plate']]

    return mastermap, control_wells, tool_wells
