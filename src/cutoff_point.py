import numpy as np

def cutoff_point(data,retpos=False):
    cutoffcurve = np.sort(np.abs(data))
    nPoints = len(cutoffcurve)
    allCoord = np.array([range(nPoints), cutoffcurve]).T #xy coords for the curve of interest

    firstPoint = allCoord[0] #0,0 point
    lineVec = allCoord[-1] - allCoord[0] #vector from 0,0 to the end of the curve
    lineVecNorm = lineVec / np.sqrt(np.sum(lineVec**2)) # normalized vector
    vecFromFirst = allCoord - firstPoint
    scalarProduct = np.sum(vecFromFirst *np.broadcast_to(lineVecNorm,[nPoints,2]), axis=1)
    vecFromFirstParallel = np.outer(scalarProduct, lineVecNorm)
    vecToLine = vecFromFirst - vecFromFirstParallel
    distToLine = np.sqrt(np.sum(vecToLine ** 2, axis=1))
    idxOfBestPoint = np.argmax(distToLine)
    if retpos:
        return idxOfBestPoint
    cutoff = cutoffcurve[idxOfBestPoint]
    return cutoff

