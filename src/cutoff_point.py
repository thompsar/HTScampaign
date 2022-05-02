import numpy as np
from scipy.optimize import curve_fit
from statsmodels import robust
import warnings


def cutoff_point(data, kind='gaussian', cutoff_limit=3.5):
    """
    Compute cutoff point for data
    kind: gaussian or elbow, gaussian sets threshold at limit*SD,
    elbow determines point of maximum curvature
    cutoff_limit: number of sds for threshold
    """
    # Values missing data should not be checked (i.e. if there was FLTPR but not SUPR data)
    if all(np.isnan(data)):
        return np.nan

    def gaussian(x, mu, sig, amp):
        return (amp/(np.sqrt(2*np.pi*sig**2)))*np.e**((-(x - mu)**2)/(2*sig**2))

    center = None
    wing_edge = None

    if kind == 'gaussian':
        # check for nan in data and remove
        data = data[np.isfinite(data)]
        counts, edges = np.histogram(data, bins='auto')
        centers = edges[:-1]+(edges[1:]-edges[0:-1])/2
        try:
            fit, __ = curve_fit(gaussian,
                                centers,
                                counts,
                                p0=[np.median(data), robust.mad(
                                    data), np.max(counts)],
                                bounds=(-np.max(counts)*100, np.max(counts)*100))
        except RuntimeError:
            folded_centers = np.append(
                centers, (centers-centers[-1])[::-1][:-1])
            folded_counts = np.append(counts, counts[1:])
            fit, __ = curve_fit(gaussian,
                                folded_centers,
                                folded_counts,
                                p0=[np.median(dataset), robust.mad(dataset), np.max(counts)])

            if np.argmax(centers) != 0:
                warnings.warn(
                    'Warning! Folding dataset to determine threshold may be innapropriate here!')
#                 print('Warning! Folding dataset to determine threshold may be innapropriate here!')
        cutoff = fit[0]+cutoff_limit*np.abs(fit[1])
        center = fit[0]
        wing_edge = cutoff_limit*np.abs(fit[1])

    elif kind == 'elbow':
        cutoffcurve = np.sort(np.abs(data))
        nPoints = len(cutoffcurve)
        # xy coords for the curve of interest
        allCoord = np.array([range(nPoints), cutoffcurve]).T

        firstPoint = allCoord[0]  # 0,0 point
        # vector from 0,0 to the end of the curve
        lineVec = allCoord[-1] - allCoord[0]
        lineVecNorm = lineVec / \
            np.sqrt(np.sum(lineVec**2))  # normalized vector
        vecFromFirst = allCoord - firstPoint
        scalarProduct = np.sum(
            vecFromFirst * np.broadcast_to(lineVecNorm, [nPoints, 2]), axis=1)
        vecFromFirstParallel = np.outer(scalarProduct, lineVecNorm)
        vecToLine = vecFromFirst - vecFromFirstParallel
        distToLine = np.sqrt(np.sum(vecToLine ** 2, axis=1))
        idxOfBestPoint = np.argmax(distToLine)

        cutoff = cutoffcurve[idxOfBestPoint]

    else:
        raise ValueError('Unkown value for kind of cutoffpoint')

    # cutoff is used for SI, center and wing_edge is for ch1/ch2 ratio%
    return cutoff, center, wing_edge
