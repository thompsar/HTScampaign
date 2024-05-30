import numpy as np
import pandas as pd


def ffill(arr, mask):
    """
    ffill array based on bool mask w/ True values to be fit, False to be propagated
    with above assumes filling happens top down row-wise (there is probably a better
    way to do this than is done below)
    from #https://stackoverflow.com/questions/41190852/most-efficient-way-to-forward-fill-nan-values-in-numpy-array?noredirect=1&lq=1
    """
    arr = arr.T
    mask = mask.T
    idx = np.where(mask, np.arange(mask.shape[1]), 0)
    np.maximum.accumulate(idx, axis=1, out=idx)
    out = arr[np.arange(idx.shape[0])[:, None], idx]
    return out.T


def variable_linker(nwaveforms, ncomponents, variable_link, fit_type='fret-distance'):
    """Creates mask for linking variables in global fit
    True represents a variable that will be fit
    False represents a variable that will be propagated from the singluar
    instance of the variable that is being minimized
    creates a mask that is (nwaveforms, ncomponents*3) (or *2 for flt), with the components
    in the order of amps, centers, sigs, and a waveform per row
    bounds need to be constructed in a similar fasion

    Parameters
    ----------
    nwaveforms : int
        number of waveforms to link
    ncomponents : int
        numer of components in the model (e.g. 2 gaussians)
    variable_link: np.array
            List of variables to link in global fit,
            e.g. ['r1', 'r2'] for distance fits (variables a, r, s)
                 ['t1', 't2'] for lifetime fits (variables a, t)
    fit_type : str, optional
        'fret-distance' (default) or 'flt'

    Returns
    -------
    pd.DataFrame
        DataFrame with True/False values for each variable/waveform
    """
    if fit_type == 'fret-distance':
        dims = 3
        var_labels = 'ars'
    elif fit_type == 'flt':
        dims = 2
        var_labels = 'at'
    else:
        raise ValueError('kind must be either fret-distance or flt')

    columns = [var + str(i) for var in var_labels for i in range(1, ncomponents + 1)]
    variable_link_mask = pd.DataFrame(
        np.zeros((nwaveforms, ncomponents * dims)), columns=columns, dtype=bool
    )

    # TODO: add error checking for variable_link to check for variables not present in columns
    # currently will simply add a column for any added variable but will later fail in fit due
    # to to lenght mismatch
    variable_link_mask.loc[:, variable_link] = True
    variable_link_mask.loc[0, :] = True
    variable_link_mask.loc[1:, :] = ~variable_link_mask.loc[1:, :]
    return variable_link_mask.values


def propagate_linked(fit_variables, variable_link_mask):
    """Propagates linked variables to all waveforms in global fit

    Parameters
    ----------
    fit_variables : np.array
        variables to be propagate
    variable_link_mask : np.array
        DataFrame with True/False values for each variable/waveform

    Returns
    -------
    np.array
        variables with linked variables propogated
    """
    holding_matrix = variable_link_mask * 0.0
    # determine number of floating parameters that are included in linked variables
    # some components of fit_variables may not be included in the global fit
    # (such as donor only frac) hence only some of the fit_variables need to be propagated
    n_floating_params = variable_link_mask.sum()
    fit_iteration = fit_variables[:n_floating_params]
    holding_matrix[variable_link_mask] = fit_iteration
    coeff_matrix = ffill(holding_matrix, variable_link_mask)

    return coeff_matrix
