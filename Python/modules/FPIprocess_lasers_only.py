#!/usr/bin/env python3

import matplotlib
matplotlib.use('AGG')

import matplotlib.pyplot as plt
import numpy as np
import os
import glob
import datetime
import fpiinfo
import argparse
import FPI

from helper_functions import *
from laser_routines import *
from center_functions import *
from pyitm.fileio import logfile

#
# This code is designed to do a bunch of different things with the
# laser images:
# 1. Simply read and make image(s)
# 2. Find the center of the image(s)
# 3. Plot out the fringes from the radial integrals
# 4. Fit the fringes with an instrument model
#

# ----------------------------------------------------------------------
# Function to parse input arguments
# ----------------------------------------------------------------------

def get_args_fpi():

    parser = argparse.ArgumentParser(description =
                                     'Process FPI data ring pattern image')

    parser.add_argument('lasers', nargs='+', \
                        help = 'list of laser files for processing')

    parser.add_argument('-subtract', \
                        help = 'subtract background', \
                        action = 'store_true')
    
    parser.add_argument('-last',  default = False,
                        action = 'store_true',
                        help = 'Only use the last laser image')
    
    parser.add_argument('-brightness',  default = False,
                        action = 'store_true',
                        help = 'Make Brightness Summary Plot')
    
    parser.add_argument('-datadir', default = '/backup/Data/Fpi', \
                        help = 'base directory for data')
    
    parser.add_argument('-secondpass',  \
                        action='store_true', default = False, \
                        help = 'read in laser log file and use average a and b')
    
    parser.add_argument('-login', default = 'lasers_first_pass.txt', \
                        help = 'log file to us to get as and bs to average')
    
    args = parser.parse_args()

    return args

# -----------------------------------------------------------------------------
# 
# -----------------------------------------------------------------------------

def fit_old_method(params, r, measuredFringes):

    # --------------------- Modified:
    # added I at start
    #order = [
    #    ['I','B'],\
    #    ['t','alpha'],\
    #    ['a1','a2', 'b0', 'b1', 'b2'], \
    #    ['t','alpha','B','I','R','a1','a2']
    #]
    order = [
        #['a1','a2'],\
        #['b0','b1','b2'],\
        ['I','B'],\
        ['alpha','R'] #,
        #['t','alpha']
    ]
    
    #order = [
    #    ['alpha'],\
    #    ['t','alpha'],\
    #    ['B','I'],\
    #    ['a1','a2'],\
    #    ['R'],\
    #    ['B','I'],\
    #    ['a1','a2'],\
    #    ['t','alpha'],\
    #    ['t','alpha','B','I','R','a1','a2'], \
    #]
    #if ESTIMATE_BLUR:
    #    order.append(['t','alpha','B','I','R','a1','a2','b0','b1','b2'])

    # set all the params in this group to "vary=True", and
    # then run inversion
                
    for group in order: 
        for param in list(params.keys()):
            if param in group:
                params[param].vary = True
            else:
                params[param].vary = False
        # Set falloff terms to false, if this instrument
        # only has a couple fringes
        laser_fit = Minimizer(FPI.Laser_Residual, \
                              params, \
                              fcn_args=(rMeasured,), 
                              fcn_kws = {'data': fringesMeasured, \
                                         'sigma': sigmaMeasured}, \
                              scale_covar = True)
        result = laser_fit.leastsq()
        params = result.params

    newParams = params
    
    return newParams, result


# ----------------------------------------------------------------------------
# MAIN:
# ----------------------------------------------------------------------------

args = get_args_fpi()

doDebug = True

print('here...')
site, instrument = get_station_info_from_directory(doDebug)

if (doDebug):
    print(' -> site and instrument : ', \
          site['Abbreviation'], \
          instrument['Abbreviation'])

data_dir = './'
results_dir = './'

laserFiles = args.lasers

doSecondPass = args.secondpass
if (doSecondPass):
    laserLogIn = args.login
    laserFirstPass = logfile.read_logfile(logfilename = laserLogIn)
    a1First = np.median(laserFirstPass['a1'])
    a2First = np.median(laserFirstPass['a2'])
    b0First = np.median(laserFirstPass['b0'])
    b1First = np.median(laserFirstPass['b1'])
    b2First = np.median(laserFirstPass['b2'])

# These define the points to start and stop the analysis on the
# laser fringe pattern:
N = instrument['N']
N0 = instrument['N0']
N1 = instrument['N1']

# Reflectivity
R = instrument['default_params']['R']

# In Harding et al [2014], these are I1 and I2:
a1 = instrument['default_params']['a1']
a2 = instrument['default_params']['a2']

# In Harding et al, these are image blur:
b0 = instrument['default_params']['b0']
b1 = instrument['default_params']['b1']
b2 = instrument['default_params']['b2']

ESTIMATE_BLUR = True

# wavelength of the laser:
lam_laser = instrument['lam_laser']

# nominal instrument thickness:
last_t = instrument['nominal_t']

nTimes = len(laserFiles)
logdata = {'times': [],
           'Thickness' : np.zeros(nTimes),
           'DeltaThickness' : np.zeros(nTimes),
           'alpha' : np.zeros(nTimes),
           'Wavelength' : np.zeros(nTimes),
           'Reflectivity' : np.zeros(nTimes),
           'Intensity' : np.zeros(nTimes),
           'Baseline' : np.zeros(nTimes),
           'CenterX' : np.zeros(nTimes),
           'CenterY' : np.zeros(nTimes),
           'PeakToValley' : np.zeros(nTimes),
           'a1' : np.zeros(nTimes),
           'a2' : np.zeros(nTimes),
           'b0' : np.zeros(nTimes),
           'b1' : np.zeros(nTimes),
           'b2' : np.zeros(nTimes),
           'chi2' : np.zeros(nTimes),
           'rMin' : np.zeros(nTimes),
           'rMax' : np.zeros(nTimes),
           'nPoints' : np.zeros(nTimes),
           'ExposureTime' : np.zeros(nTimes),
           'CCD_Temperature' : np.zeros(nTimes)}

for iTime, laserFile in enumerate(laserFiles):
    print('Processing Laser : ', laserFile)
    data = FPI.ReadIMG(laserFile)
    image = np.asarray(data)
    (cx,cy) = FPI.FindCenter(image, max_r = 250)
    print('  -> center x, y : ', cx, cy)

    exposureTime = data.info['ExposureTime']
    ccdTemperature = data.info['CCDTemperature']

    annuli = FPI.FindEqualAreas(image, cx, cy, N)

    # Perform annular summation
    laser_spectra, laser_sigma = FPI.AnnularSum(image, annuli, 0)
    fringesMeasured = laser_spectra[N0:N1]
    sigmaMeasured = laser_sigma[N0:N1]
    rMeasured = annuli['r'][N0:N1]

    # Magnification Constant:
    alpha = \
        instrument['pix_size'] / \
        instrument['focal_length'] * \
        data.info['XBinning'] * 0.999125
    # Intensity and background by looking at fringes
    I = np.percentile(fringesMeasured,98) - np.percentile(fringesMeasured,2)
    #I = laser_spectra.max() - laser_spectra.min()
    peakToValley = I
    print('  -> Laser peak to valley intensity : ', I)
    print('  -> Reflectivity Initial Value : ', R)

    # CCD bias (background intensity):
    B = fringesMeasured.min()
    #B = np.percentile(fringesMeasured,2)
    laser_params = Parameters()
    laser_params.add('n', value = 1.0,       vary = False)
    laser_params.add('t', value = None,      vary = False) 
    laser_params.add('lam', value = lam_laser, vary = False)
    laser_params.add('R', value = R, vary = False)
    laser_params.add('alpha', value = alpha,     vary = False)
    laser_params.add('I', value = I,         vary = False)
    laser_params.add('B', value = B,         vary = False)
    laser_params.add('a1', value = a1,      vary = False)
    laser_params.add('a2', value = a2,       vary = False)
    laser_params.add('b0', value = b0,       vary = False)
    laser_params.add('b1', value = b1,       vary = False)
    laser_params.add('b2', value = b2,       vary = False)
    
    # To find a good initial guess for "t", we'll need to
    # do a grid search.  Search over 1 FSR around the last
    # solved-for value (or the nominal value, if this is
    # first trial).  TODO: make this grid search a
    # separate general function.
    def goodness(t):
        # return the correlation between the fringe with
        # this t and the data
        laser_params['t'].value = t
        fringe = FPI.Laser_FringeModel(laser_params, rMeasured)
        top = np.dot(fringe, fringesMeasured)
        bot = np.linalg.norm(fringe) * np.linalg.norm(fringesMeasured)
        return top/bot

    nC = 51

    paramVar = 't'
    paramMean = last_t
    paramDelta = lam_laser/4.0

    #results = sweep_fitter(laser_params, rMeasured, fringesMeasured, \
    #                       paramVar, paramMean, paramDelta, nC)
    #print('Initial Results : ', results['bestValueCC'], results['iCC'])
    
    #nTries = 4
    #div = 4.0
    #best_t = last_t
    #iTry = 0
    #while (div < 3.0):
    #    
    #    paramDelta = lam_laser / div
    #    paramMean = best_t
    #    results = sweep_fitter(laser_params, rMeasured, fringesMeasured, \
    #                           paramVar, paramMean, paramDelta, nC)
    #    print(' -> Results at iTry = ', iTry, results['bestValueCC'], results['iCC'])
    #    best_t = results['bestValueCC']
    #    index = results['iCC']
    #    if ((index < 5) or (index > nC*0.9)):
    #        div = div / 2
    #    else:
    #        div = div * 2
    #    iTry = iTry + 1

    dt0 = lam_laser

    if (doSecondPass):
        best_t = fit_t(laser_params, paramMean, dt0, rMeasured, \
                       fringesMeasured, nC)
    else:
        best_t = instrument['nominal_t']
        #best_t = 0.0128061301
    laser_params['t'].value = best_t
    print('  -> Best (fit) thickness : ', best_t)

    laser_params, result = fit_old_method(laser_params, \
                                          rMeasured, \
                                          fringesMeasured)
    
    if (doSecondPass):
        a1 = a1First
        a2 = a2First
        print('a1, a2, during second pass : ', a1, a2)
    else:
        print('a1, a2, before : ', a1, a2)
        a1, a2 = fit_as(laser_params, rMeasured, fringesMeasured)
        print(' -> a1, a2, after : ', a1, a2)
    laser_params['a1'].value = a1
    laser_params['a2'].value = a2

    laser_params, result = fit_old_method(laser_params, \
                                          rMeasured, \
                                          fringesMeasured)
    
    if (doSecondPass):
        b0 = b0First
        b1 = b1First
        b2 = b2First
        print('b0, b1, a2, during second pass : ', b0, b1, b2)
    else:
        print('b0, b1, b2, before : ', b0, b1, b2)
        b0, b1, b2 = fit_bs(laser_params, rMeasured, fringesMeasured)
        print(' -> b0, b1, b2 after : ', b0, b1, b2)
    laser_params['b0'].value = b0
    laser_params['b1'].value = b1
    laser_params['b2'].value = b2

    laser_params, result = fit_old_method(laser_params, \
                                          rMeasured, \
                                          fringesMeasured)

    paramMean = laser_params['t'].value
    if (doSecondPass):
        best_t = fit_t(laser_params, paramMean, dt0, rMeasured, fringesMeasured, nC)
    else:
        best_t = 0.0128061301
        best_t = instrument['nominal_t']
    laser_params['t'].value = best_t
    
    fringe = FPI.Laser_FringeModel(laser_params, rMeasured)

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
    cax1 = ax1.pcolor(image, cmap = 'magma', vmin = m-3*s, vmax = m+3*s)
    cbar1 = fig.colorbar(cax1, ax = ax1, shrink = 0.5, pad=0.01)
    ax1.set_aspect(1.0)
    ax1.axhline(cy)
    ax1.axvline(cx)

    #measuredFringes = laser_spectra
    debiasedMeasured = fringesMeasured - np.min(fringesMeasured)
    debiasedFringe = fringe - np.min(fringesMeasured)
        
    axB = fig.add_axes([0.07, 0.35, 0.9, 0.30])
    axB.plot(rMeasured**2, debiasedMeasured)
    axB.plot(rMeasured**2, debiasedFringe)
    axB.axvline(annuli['r'][N0]**2)
    nFringes = 11
    dn2 = (annuli['r'][N1-1]**2 - annuli['r'][N0]**2) / nFringes
    xLoc = annuli['r'][N0]**2
    for iFringe in range(nFringes+1):
        axB.axvline(xLoc)
        xLoc = xLoc + dn2
    
    mini = np.min([np.min(debiasedFringe), np.min(debiasedMeasured)])
    maxi = np.max([np.max(debiasedFringe), np.max(debiasedMeasured)])
    
    dY = (maxi-mini) / 12.0
    dX = np.max(rMeasured**2)/4
    iX = 2 * dX
    nX = 0
    maxNx = 7
    iY = maxi + dY * maxNx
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
            iY = maxi + dY * maxNx
            nX = 0
            iX = iX + dX

    sParam = 'chi2: %f' % result.redchi
    axB.text(iX, iY, sParam)

    axC = fig.add_axes([0.07, 0.03, 0.9, 0.29])
    diff = (debiasedMeasured - debiasedFringe)
    axC.plot(rMeasured**2, diff)
    #axC.axvline(annuli['r'][N0]**2)
    axC.axhline(0.0, linestyle = ':', color = 'k')
    axC.set_ylim(-50.0,50.0)
    axC.axhline(np.mean(diff), linestyle = ':', color = 'r')

    nFringes = 11
    dn2 = (annuli['r'][N1-1]**2 - annuli['r'][N0]**2) / nFringes
    xLoc = annuli['r'][N0]**2
    for iFringe in range(nFringes+1):
        axC.axvline(xLoc)
        d = np.abs(annuli['r'] - np.sqrt(xLoc))
        iLoc = np.argmin(d)
        axC.text(xLoc + 30, 40, '%d' % iLoc)
        xLoc = xLoc + dn2
    
    plotFile = laserFile + '.png'
    print('  --> Outputting plotfile : ', plotFile)
    fig.savefig(plotFile)
    plt.close(fig)

    logdata['times'].append(data.info['LocalTime'])
    t = result.params['t'].value
    deltat = result.params['t'].value - \
        np.floor(result.params['t'].value * 1000.0)/1000.0
    logdata['Thickness'][iTime] = t - deltat
    logdata['DeltaThickness'][iTime] = deltat
    logdata['alpha'][iTime] = result.params['alpha'].value
    logdata['Wavelength'][iTime] = result.params['lam'].value
    logdata['Reflectivity'][iTime] = result.params['R'].value
    logdata['Intensity'][iTime] = result.params['I'].value
    logdata['Baseline'][iTime] = result.params['B'].value
    logdata['CenterX'][iTime] = cx
    logdata['CenterY'][iTime] = cy
    logdata['PeakToValley'][iTime] = peakToValley
    logdata['a1'][iTime] = result.params['a1'].value
    logdata['a2'][iTime] = result.params['a2'].value
    logdata['b0'][iTime] = result.params['b0'].value
    logdata['b1'][iTime] = result.params['b1'].value
    logdata['b2'][iTime] = result.params['b2'].value
    logdata['rMin'][iTime] = rMeasured[0]
    logdata['rMax'][iTime] = rMeasured[-1]
    logdata['nPoints'][iTime] = len(rMeasured)
    logdata['chi2'][iTime] = result.redchi
    logdata['ExposureTime'][iTime] = exposureTime
    logdata['CCD_Temperature'][iTime] = ccdTemperature

message = os.getcwd()
logfile.write_log(logdata, \
                  fileHeader = site['Abbreviation'] + '_lasers', \
                  message = '')
