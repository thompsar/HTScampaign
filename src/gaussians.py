import numpy as np

# TODO: Add normalization flag to both flavors of gaussians
def gaussians(r, amps, centers, sigs):
    """Sum of gaussians for single instance of ncomponent distribution

    Parameters
    ----------
    r : np.array
        distance vector of same dimiensonality as kernel (self.dimensions)
    amps : np.ndarray (1,ncomponents)
        amplitudes of each gaussian
    centers : np.ndarray (1,ncomponents)
        centers of each gaussian
    sigs : np.ndarray (1,ncomponents)
        standard deviations of each gaussian

    Returns
    -------
    np.ndarray (self.dimensions)
        sum of gaussians
    """
    
    # return np.sum((amps[:, None] *
    #                np.exp(-((r-centers[:, None])**2/(2*sigs[:, None]**2)))),
    #               axis=0)
    return np.sum((amps[:, None]/ (sigs[:, None]*np.sqrt(2*np.pi))*
                   np.exp(-((r-centers[:, None])**2/(2*sigs[:, None]**2)))),
                  axis=0)


def nd_gaussians(r, amps, centers, sigs):
    """Sum of gaussians for multiple (n) instances of ncomponent distribution

    Parameters
    ----------
    r : np.array
        distance vector of same dimiensonality as kernel (self.dimensions)
    amps : np.ndarray (n,ncomponents)
        amplitudes of each gaussian
    centers : np.ndarray (n,ncomponents)
        centers of each gaussian
    sigs : np.ndarray (n,ncomponents)
        standard deviations of each gaussian

    Returns
    -------
    np.ndarray (self.dimensions, n) (transposed to match shape of kernel in dot product)
        sum of gaussians
    """
    return np.sum((amps[:, :, None] *
                   np.exp(-((r-centers[:, :, None])**2/(2*sigs[:, :, None]**2)))),
                  axis=1).T
