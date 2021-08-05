import pandas as pd

def compute_cvs(df,iterables, metric = 'Lifetime', control = 'DMSO', pinwise = False, pins = 8):
    if control is not list:
        control = [control]
    
    if pinwise:
        rows = df.Row.drop_duplicates().values
        pinRows = rows.reshape(pins,int(rows.shape[0]/pins))
        
        pincv = pd.DataFrame()
        for pin,pinRow in enumerate(pinRows,start = 1):
            cvs = df[(df.Compound == 'DMSO') & df.Row.isin(pinRow)].groupby(list(iterables))[metric].describe()[['mean','std']]
            cvs['%CV'] = cvs['std']/cvs['mean']*100
            cvs['Pin'] = pin
            pincv = pincv.append(cvs)
        cvs = pincv.pivot_table(values = ['%CV'], index = list(iterables), columns = 'Pin')

        
    else:
        cvs = df[df.Compound.isin(control)].groupby(list(iterables))[metric].describe()[['mean','std']]
        cvs['%CV'] = cvs['std']/cvs['mean']*100
    return cvs