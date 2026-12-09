#!/usr/bin/env python3

import matplotlib
matplotlib.use('AGG')

import matplotlib.pyplot as plt
import numpy as np

def plot_image_and_fringes(image, fringesMeasured, fringesFitted, \
                           result, cx, cy, rMeasured, N0, N1, \
                           plotFile, vel = None, \
                           mini = None, maxi = None):
    
    # ---------------------------------------------------------------
    # plotting:
    
    print('  -> chi2 : ', result.redchi)
    for param in result.params.keys():
        print('  ->  ', param, ' : ', result.params[param].value)
    fig = plt.figure(figsize=(10, 10))
    plt.rcParams.update({'font.size': 14})

    ax1 = fig.add_axes([0.075, 0.65, 0.36, 0.36])
    m = np.mean(image)
    s = np.std(image)
    if (not mini):
        mini = m-3*s
    if (not maxi):
        maxi = m+3*s
    
    cax1 = ax1.pcolor(image, cmap = 'magma', vmin = mini, vmax = maxi)
    cbar1 = fig.colorbar(cax1, ax = ax1, shrink = 0.5, pad=0.01)
    ax1.set_aspect(1.0)
    ax1.axhline(cy)
    ax1.axvline(cx)

    debiasedMeasured = fringesMeasured - np.min(fringesMeasured)
    debiasedFringe = fringesFitted - np.min(fringesMeasured)
        
    axB = fig.add_axes([0.07, 0.35, 0.9, 0.30])
    axB.plot(rMeasured**2, debiasedMeasured)
    axB.plot(rMeasured[N0:N1]**2, debiasedFringe)
    #axB.axvline(rMeasured[N0]**2)
    #axB.set_ylim(0.0, maxi - mini)
    axB.set_xlim(0.0, np.max(rMeasured**2))
    nFringes = 11
    dn2 = (rMeasured[-1]**2 - rMeasured[0]**2) / nFringes
    i = N0
    xLocs = []
    nPts = len(debiasedFringe)
    for i in range(nPts-1):
        #Capture local maxima
        if ((debiasedFringe[i-1] < debiasedFringe[i]) and \
            (debiasedFringe[i+1] < debiasedFringe[i])):
            xLocs.append(rMeasured[i+N0]**2)
            axB.axvline(xLocs[-1])
            
        #for iFringe in range(nFringes+1):
        #axB.axvline(xLocs[-1])
        #xLoc = xLoc + dn2

    mini = np.min([np.min(debiasedFringe), np.min(debiasedMeasured)])
    maxi = np.max([np.max(debiasedFringe), np.max(debiasedMeasured)])
    
    dY = (maxi-mini) / 12.0
    dX = np.max(rMeasured**2) / 4.5
    iX = 2.0 * dX
    nX = 0
    maxNx = 7
    iY = (maxi-mini) + dY * maxNx
    for param in result.params.keys():
        f = '%f'
        if (param == 'alpha'):
            f = '%10.3e'
        if (param == 'lam'):
            f = '%10.3e'
        if (param == 't'):
            f = '%12.10f'
        sParam = param + ': ' + f % result.params[param].value
        axB.text(iX, iY, sParam)
        iY = iY - dY
        nX = nX + 1
        if (nX == maxNx):
            iY = (maxi-mini) + dY * maxNx
            nX = 0
            iX = iX + dX

    if (vel):
        sParam = 'los vel: %f' % vel
    else:
        sParam = 'chi2: %f' % result.redchi
    axB.text(iX, iY, sParam)

    axC = fig.add_axes([0.07, 0.03, 0.9, 0.29])
    diff = (debiasedMeasured[N0:N1] - debiasedFringe)
    axC.plot(rMeasured[N0:N1]**2, diff)
    #axC.axvline(annuli['r'][N0]**2)
    axC.axhline(0.0, linestyle = ':', color = 'k')
    meanDiff = np.mean(diff)
    stdDiff = np.std(diff)
    axC.set_ylim(meanDiff - 2*stdDiff, meanDiff + 2*stdDiff)
    axC.axhline(np.mean(diff), linestyle = ':', color = 'r')
    axC.set_xlim(0.0, np.max(rMeasured**2))
    for xLoc in xLocs:
        axC.axvline(xLoc)

    print('  --> Outputting plotfile : ', plotFile)
    fig.savefig(plotFile)
    plt.close(fig)

    
    
