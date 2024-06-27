import numpy as np
from scipy.optimize import nnls
from fnnls import fnnls
from src.fnnlsa import FNNLSa


def tikhonov(waveform, kernel, Lmatrix, alpha=1, method='fnnls'):
    """Performs Tikhonov regularization
    Minimizes the following cost function:
    ||Ax - b||^2 + alpha*||L*x||^2
    Where A is the kernel, x is the fit coefficients, b is the waveform(s)
    Minimization via nnls is handled for each term by stacking them vertically and equating
    alpha*L*x to a zero vector

    Parameters
    ----------
    alpha : float, optional
        Regularization parameter, by default 1
    global_masks : np.array, optional
        Mask for global fitting, by default []

    Returns
    -------
    np.array
        Regularized kernel
    """

    if waveform.ndim > 1:
        nwaveforms = waveform.shape[0]
        Amat = np.concatenate([np.tile(kernel, (nwaveforms, 1)), alpha * Lmatrix])
        bvec = np.concatenate([waveform.flatten(), np.zeros(Lmatrix.shape[0])])
    else:
        Amat = np.concatenate([kernel, alpha * Lmatrix])
        # Note: flatten is needed below because passing a single waveform in with global_mask wraps it in an extra dimension
        # see you other bug notes on checking ndim of waveform
        bvec = np.concatenate([waveform.flatten(), np.zeros(Lmatrix.shape[0])])

    if method == 'nnls':
        return nnls(Amat, bvec)[0]
    elif method == 'fnnls':
        return fnnls(Amat, bvec)[0]
    elif method == 'fnnlsa':
        ATA = Amat.T @ Amat
        ATb = Amat.T @ bvec
        return FNNLSa(ATA, ATb)[0]
    else:
        raise ValueError('method must be nnls, fnnls or fnnlsa')
