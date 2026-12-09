#!/usr/bin/env python3

import matplotlib
matplotlib.use('AGG')

import matplotlib.pyplot as plt
import numpy as np
from scipy import interpolate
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
from plotting_routines import *

# ----------------------------------------------------------------------
# Function to parse input arguments
# ----------------------------------------------------------------------

def get_args_fpi():

    parser = argparse.ArgumentParser(description =
                                     'Process FPI data ring pattern image')

    parser.add_argument('sky', nargs='+', \
                        help = 'list of sky files for processing')

    parser.add_argument('-laser', default = 'none', \
                        help = 'laser log file with parameters')

    parser.add_argument('-n0', default = -1, type = int, \
                        help = 'first radial point to use (-1 = use file val)')
    parser.add_argument('-n1', default = -1, type = int, \
                        help = 'last radial point to use (-1 = use file val)')
    
    parser.add_argument('-step', default = 1, type = int, \
                        help = 'step size for sky file iteration (all=1)')
    
    parser.add_argument('-fita',  \
                        action='store_true', default = False, \
                        help = 'fit a and b')
    parser.add_argument('-constanta',  \
                        action='store_true', default = False, \
                        help = 'use the constants for a and b found in the config')
    
    args = parser.parse_args()

    return args

# ----------------------------------------------------------------------
# We need to make cubic splines of the parameters
# ----------------------------------------------------------------------

def cubic_spline_all_params(laserData):

    exclude = ['Year',
               'Month',
               'Day',
               'Hour',
               'Minute',
               'Second',
               'times',
               'rMin',
               'rMax',
               'nPoints',
               'ExposureTime',
               'CC_Temperature',
               'vars']

    vars = laserData['vars']

    nTimes = len(laserData['times'])

    # Grad the roughly center time and calculate dtLasers for cubic spline:
    nMid = int(nTimes/2)
    tMid = laserData['times'][nMid]
    dtLasers = np.zeros(nTimes)
    for iTime in range(nTimes):
        dtLasers[iTime] = (laserData['times'][iTime] - tMid).total_seconds()
    
    laserSplines = {'tMid': tMid,
                    'dtLasers': dtLasers}

    for var in vars:
        if (not(var in exclude)):
            p = laserData[var]
            # This should be the error, but we don't have that:
            w = np.ones(np.shape(p))
            s = nTimes
            # this is not a result at times, but a method for getting
            # the value given a dt:
            splineFit = interpolate.UnivariateSpline(dtLasers, p, w=w, s=s)
            laserSplines[var] = splineFit

            # Need some of the raw measurements also:
            laserSplines['raw_' + var] = laserData[var]
            
    return laserSplines


# ----------------------------------------------------------------------
# Provide the radius array
# ----------------------------------------------------------------------

def calculate_radius(laserData):

    nPts = int(laserData['nPoints'][iTime])
    rMin2 = laserData['rMin'][iTime]**2
    rMax2 = laserData['rMax'][iTime]**2
    dr2 = (rMax2 - rMin2) / (nPts - 1)
    radius = np.sqrt(np.linspace(rMin2, rMax2, num = nPts))

    return radius


# ----------------------------------------------------------------------
# Move fits into params
# ----------------------------------------------------------------------

def move_fits_into_params(laserSplines, dt, useMeans = False):
    
    if (useMeans):
        # get the laser fit parameters at the given time:
        centerX = np.mean(laserSplines['CenterX'])
        centerY = np.mean(laserSplines['CenterY'])
        # The thickness is in two parts, since the delta is so small:
        thickness = np.mean(laserSplines['Thickness'])
        dThickness = np.mean(laserSplines['DeltaThickness'])
        t = thickness + dThickness
        lam = np.mean(laserSplines['Wavelength'])
        R = np.mean(laserSplines['Reflectivity'])
        alpha = np.mean(laserSplines['alpha'])
        I = np.mean(laserSplines['Intensity'])
        B = np.mean(laserSplines['Baseline'])
        a1 = np.mean(laserSplines['a1'])
        a2 = np.mean(laserSplines['a2'])
        b0 = np.mean(laserSplines['b0'])
        b1 = np.mean(laserSplines['b1'])
        b2 = np.mean(laserSplines['b2'])
    else:
        # get the laser fit parameters at the given time:
        centerX = laserSplines['CenterX'](dt)
        centerY = laserSplines['CenterY'](dt)
        # The thickness is in two parts, since the delta is so small:
        thickness = laserSplines['Thickness'](dt)
        dThickness = laserSplines['DeltaThickness'](dt)
        t = thickness + dThickness
        lam = laserSplines['Wavelength'](dt)
        R = laserSplines['Reflectivity'](dt)
        alpha = laserSplines['alpha'](dt)
        I = laserSplines['Intensity'](dt)
        B = laserSplines['Baseline'](dt)
        a1 = laserSplines['a1'](dt)
        a2 = laserSplines['a2'](dt)
        b0 = laserSplines['b0'](dt)
        b1 = laserSplines['b1'](dt)
        b2 = laserSplines['b2'](dt)

    #alpha = np.mean(laserSplines['alpha'])
    #I = np.mean(laserSplines['Intensity'])
    #alpha = 8.65761494925753e-05
    #alpha = 8.655e-05 # minus to right
    #alpha = 8.66e-05 # minus 5 to right
    #alpha = 8.67e-05 # minus 5 to the left!
    #alpha = 8.66e-05 # minus 5 to right
    #I = 906.6027919248329
    print(' -> Alpha : ', alpha)
    print(' -> I : ', I)
    # Set the fitting parameter guesses
    sky_params = Parameters()
    sky_params.add('t', value = t, vary = False)
    sky_params.add('lam', value = lam, vary = False)
    sky_params.add('R', value = R, vary = False)
    sky_params.add('alpha', value = alpha, vary = False)
    sky_params.add('I', value = I, vary = False)
    sky_params.add('B', value = B, vary = False)
    da1 = np.abs(a1) * 1.0
    da2 = np.abs(a2) * 1.0
    sky_params.add('a1', value = a1, vary = False)
    sky_params.add('a2', value = a2, vary = False)
    sky_params.add('b0', value = b0, vary = False)
    sky_params.add('b1', value = b1, vary = False)
    sky_params.add('b2', value = b2, vary = False)
    sky_params.add('n', value = 1.0, vary = False)

    return sky_params, centerX, centerY
    
    
# Define function to characterize the wind error arising from etalon
# gap fluctuations
def calc_wind_calib_error(dt, gaps, my_dt):
    '''
    Calculate the error induced by the inaccurate (not imprecise!) knowledge
        of the etalon gap, at the time indicated.
        INPUTS:
            dt: array of floats, number of seconds since first laser exposure,
                for each laser exposure. The first element should be 0.
            gaps: array of floats, the estimated gap at each laser time
            my_dt: number of seconds since first laser exposure: the time you want
                   to calculate the calibration error at.
        OUTPUTS:
            wind_cal_error: m/s. This is nan if it's not straddled by laser
                            exposures.
        HISTORY:
            2015 Feb 02: Written by Brian J. Harding
            2015 Jun 30: Rewritten by Brian J. Harding to use gap temporal curvature
                         instead of gradient as proxy for calibration error.
    '''

    c = 3e8
    #dt = np.array([(laser_time - laser_times[0]).total_seconds() for laser_time in laser_times])

    if my_dt < dt[0] or my_dt > dt[-1]: # not bounded by laser images
        return np.nan
    elif my_dt < dt[1]: # extrapolate from second laser image
        my_dt = dt[1]
    elif my_dt > dt[-2]: # extrapolate from second-to-last laser image
        my_dt = dt[-2]

    # Calculate the cal_error at each laser image and linearly
    # interpolate to my_dt
    cal_error_vec = np.zeros(len(dt))
    for k in range(1,len(dt)-1):
        # Extract gap before, during, and after this image
        gt0 = dt[k-1]
        gt1 = dt[k]
        gt2 = dt[k+1]
        g0 = gaps[k-1]
        g1 = gaps[k]
        g2 = gaps[k+1]
        # Estimate uncertainty due to curvature
        g1interp = (gt1-gt0) * (g2-g0)/(gt2-gt0) + g0
        g1diff = g1 - g1interp
        # Convert to an uncertainty in wind
        cal_error = abs(c/g1*g1diff)
        cal_error_vec[k] = cal_error

    # linearly interpolate to my_dt
    sfit = interpolate.interp1d(dt[1:-1], cal_error_vec[1:-1])
    wind_cal_error = sfit(my_dt)
    return wind_cal_error

# ----------------------------------------------------------------------
# Fit a single sky image
# ----------------------------------------------------------------------

def fit_sky_image(skyData, laserSplines, instrument, \
                  N, n0, n1, useMeans = False, \
                  outFile = 'test.png', \
                  mini = None, maxi = None, \
                  aAndb = None, \
                  doFitA = True, doFitB = True, fitAsecond = True):

    c = 299792458.
    k = 1.3806503e-23
    m = 16/6.0221367e26

    timeReference = laserSplines['tMid']
    dtSky = (skyData['LocalTime'] - timeReference).total_seconds()

    sky_params, centerX, centerY = \
        move_fits_into_params(laserSplines, dtSky, useMeans = useMeans)
    # But change the sky wavelength to lam0
    sky_params['lam'].value = instrument['lam0']
    if (aAndb):
        sky_params['a1'].value = aAndb['a1']
        sky_params['a2'].value = aAndb['a2']
        sky_params['b0'].value = aAndb['b0']
        sky_params['b1'].value = aAndb['b1']
        sky_params['b2'].value = aAndb['b2']
    
    skyImage = skyData['image']
    flags = []

    if skyData['CCDTemperature'] > MAX_CCD_TEMP:
        flags.append[iFlag_CCD_Over_Temp_]

    # Calculate the annuli to use for this time
    annuli = FPI.FindEqualAreas(skyImage, centerX, centerY, N)

    rMeasured = annuli['r']
    
    # Perform the annular summation
    sky_spectra, sky_sigma = FPI.AnnularSum(skyImage, annuli, 0)

    print('  --> Intesity diff on sky spectra : ', \
          np.max(sky_spectra) - np.min(sky_spectra), np.min(sky_spectra), np.max(sky_spectra))

    N0 = n0
    N1 = n1
    print(N0, N1)
    
    # Set up the forward model
    L = 301
    lam0 = instrument['lam0']
    FRINGEFACTOR = 1.1     
    last_lamc = lam0 # nominal value of line center

    A_1D, lamvec = FPI.get_conv_matrix_1D(sky_params, \
                                          annuli['r'][N0:N1], \
                                          L, \
                                          lam0)

    # forward model works along the edges of the image
    sky_sigma[N0:N0+5] = sky_sigma[N0:N0+5]*10
    sky_sigma[N1-5:N1] = sky_sigma[N1-5:N1]*10

    # Come up with good initial guesses for the sky parameters
    skyI_guess = sky_spectra[N0:N1].max() - sky_spectra[N0:N1].min()
    skyB_guess = 0.0
    ccdB_guess = sky_spectra[N0:N1].min()

    # We'll do a grid search to find a good value for lamc
    sky_params.add('lamc', value = lam0, vary = True)
    sky_params.add('T', value = 1000, vary = True, min = 20., max = 5000.0)
    sky_params.add('skyI', value = skyI_guess, vary = True, min = 0.0)
    sky_params.add('skyB', value = skyB_guess, vary = True)
    # Don't try to estimate skym (or should we?)
    sky_params.add('skym', value = 0.0, vary = False) 
    sky_params.add('ccdB', value = ccdB_guess, vary = True)
    # This is determined by chemistry so it can't change.
    sky_params.add('lam0', value = lam0, vary = False)

    # Do a grid search to find a good starting value for lamc.
    # The instrument bias might mean that lam0 is a really bad
    # value to start with.  Search over one FSR around the
    # last solved-for value (or the nominal value, if it's the
    # first run).  It's not really important to sort by
    # direction, since the instrument bias dominates.
    def goodness(lamc):
        # return the correlation between the fringe with this
        # lamc and the data
        sky_params['lamc'].value = lamc
        fringe = FPI.Sky_FringeModel(sky_params, \
                                     annuli['r'][N0:N1], \
                                     lamvec, \
                                     A_1D)
        top = np.dot(fringe, sky_spectra[N0:N1])
        bot = (np.linalg.norm(fringe)*np.linalg.norm(sky_spectra[N0:N1]))
        return top/bot
    FSR = lam0**2/(2*sky_params['t'].value)

    lamc_candidates = np.linspace(last_lamc - FSR/2, last_lamc + FSR/2, 50)
    corrvec = np.array([goodness(lamc) for lamc in lamc_candidates])
    #print('Searching for best lam')
    best_lamc = lamc_candidates[corrvec.argmax()]
    sky_params['lamc'].value = best_lamc

    # Take the inversion in steps
    order = [
        ['skyI'],\
        ['skyI', 'ccdB', 'skyB', 'lamc', 'T'], \
        ['skyI','ccdB'],\
        ['skyI', 'ccdB', 'skyB', 'lamc', 'T'], \
        ['skyI', 'ccdB', 'skyB'], \
        ['skyI', 'ccdB', 'skyB', 'lamc', 'T'], \
    ]

    # set all the params in this group to "vary=True", and then run
    # inversion
    for group in order: 
        for param in list(sky_params.keys()):
            if param in group:
                sky_params[param].vary = True
            else:
                sky_params[param].vary = False
        print(' -> Varying : ', group)
        sky_fit = Minimizer(FPI.Sky_Residual, \
                            sky_params, \
                            fcn_args = (annuli['r'][N0:N1], \
                                        lamvec, \
                                        A_1D), \
                            fcn_kws = {'data': sky_spectra[N0:N1], \
                                       'sigma': sky_sigma[N0:N1]}, \
                            scale_covar = True)
        sky_fit.prepare_fit()
        result = sky_fit.leastsq()
        sky_params = result.params

    convMatrix = {'A_1D': A_1D, \
                  'lamvec': lamvec}

    if (doFitA):
    
        # Let's play around with this fit....
        a1 = sky_params['a1'].value
        a2 = sky_params['a2'].value
        print('a1, a2, before (first) : ', a1, a2)
        a1, a2 = fit_as(sky_params, rMeasured[N0:N1], sky_spectra[N0:N1], \
                        isLaser = False, instrument = instrument, \
                        convMatrix = convMatrix)
        sky_params['a1'].value = a1
        sky_params['a2'].value = a2
        print(' -> a1, a2, after (first) : ', a1, a2)

    if (doFitB):
        
        b0 = sky_params['b0'].value
        b1 = sky_params['b1'].value
        b2 = sky_params['b2'].value
        print(' -> b0, b1, b2, before : ', b0, b1, b2)
        b0, b1, b2 = fit_bs(sky_params, rMeasured[N0:N1], sky_spectra[N0:N1], \
                            isLaser = False, instrument = instrument, \
                            convMatrix = convMatrix)
        sky_params['b0'].value = b0
        sky_params['b1'].value = b1
        sky_params['b2'].value = b2
        print(' -> b0, b1, b2, after : ', b0, b1, b2)

    if (fitAsecond):
        
        # Let's play around with this fit....
        a1 = sky_params['a1'].value
        a2 = sky_params['a2'].value
        print('a1, a2, before (second) : ', a1, a2)
        a1, a2 = fit_as(sky_params, rMeasured[N0:N1], sky_spectra[N0:N1], \
                        isLaser = False, instrument = instrument, \
                        convMatrix = convMatrix)
        sky_params['a1'].value = a1
        sky_params['a2'].value = a2
        print(' -> a1, a2, after (second) : ', a1, a2)

    # Take the inversion in steps
    order = [
        ['skyI'],\
        ['skyI','ccdB'],\
        ['skyI', 'ccdB', 'skyB'], \
        ['skyI', 'ccdB', 'skyB', 'lamc', 'T'], \
    ]

    # set all the params in this group to "vary=True", and then run
    # inversion
    for group in order: 
        for param in list(sky_params.keys()):
            if param in group:
                sky_params[param].vary = True
            else:
                sky_params[param].vary = False
        sky_fit = Minimizer(FPI.Sky_Residual, \
                            sky_params, \
                            fcn_args = (annuli['r'][N0:N1], \
                                        lamvec, \
                                        A_1D), \
                            fcn_kws = {'data': sky_spectra[N0:N1], \
                                       'sigma': sky_sigma[N0:N1]}, \
                            scale_covar = True)
        sky_fit.prepare_fit()
        result = sky_fit.leastsq()
        sky_params = result.params
    
    # Redo the fit using only points near the spectral peak
    # (determined by fringefactor)
    if FRINGEFACTOR < 1.0:
        alpha = sky_params['alpha'].value
        t = sky_params['t'].value
        n = sky_params['n'].value
        lamc = sky_params['lamc'].value

        r = annuli['r'][N0:N1]
        m = 2 * n * t / lamc * np.cos(alpha * r)

        idx = abs(m - m.round()) < FRINGEFACTOR/2

        r2 = r[idx]
        temp = sky_spectra[N0:N1]
        sky_spectra2 = temp[idx]
        temp = sky_sigma[N0:N1]
        sky_sigma2 = temp[idx]

        A_1D2, lamvec2 = FPI.get_conv_matrix_1D(sky_params, r2, L, lam0)

        sky_fit = Minimizer(FPI.Sky_Residual, \
                            sky_params, \
                            fcn_args = (r2, lamvec2, A_1D2), \
                            fcn_kws = {'data' : sky_spectra2, \
                                       'sigma': sky_sigma2})
        sky_fit.prepare_fit()
        sky_fit.scale_covar = True
        result = sky_fit.leastsq()
        sky_params = result.params

    lamc = sky_params['lamc'].value
    sigma_lamc = sky_params['lamc'].stderr
        
    # convert Doppler shift to velocity
    losV = c * (lamc/lam0 - 1)
    temperature = result.params['T'].value
    
    rawBaseThickness = laserSplines['raw_Thickness']
    rawDeltaThickness = laserSplines['raw_DeltaThickness']
    rawThickness = rawBaseThickness + rawDeltaThickness
    sigmaCalV = calc_wind_calib_error(laserSplines['dtLasers'], \
                                      rawThickness, \
                                      dtSky)
    # Need some errors from laser fit!
    #sigma_lamc_gap = np.median(laser_stderr['t']) * \
    #    lam0 / np.median(rawThickness)

    # Fit error on LOS wind
    sigmaFitV = c * sigma_lamc / lam0

    sigmaLOSwind = np.sqrt(sigmaFitV**2 + sigmaCalV**2)
    sigmaTemperature = result.params['T'].stderr

    fit = {'los': losV,
           'temperature': temperature,
           'sigmaLOSwind': sigmaLOSwind,
           'sigmaTemperature': sigmaTemperature,
           'sigmaFitV': sigmaFitV,
           'sigmaCalV': sigmaCalV}

    for key in sky_params.keys():
        fit[key] = sky_params[key].value
        if (np.abs(sky_params[key].stderr) > 0.0):
            fit[key + '_std'] = sky_params[key].stderr

    fringesFitted = FPI.Sky_FringeModel(sky_params, \
                                        annuli['r'][N0:N1], \
                                        lamvec, \
                                        A_1D)

    # Make some plots:
    plot_image_and_fringes(skyImage, sky_spectra, fringesFitted, \
                           result, centerX, centerY, rMeasured, N0, N1, \
                           outFile, vel = losV, mini = mini, maxi = maxi)

    return fit
    

# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Main Code
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------

args = get_args_fpi()

doDebug = True

site, instrument = get_station_info_from_directory(doDebug)

doFitAandB = args.fita
doUseConstantAandB = args.constanta

if (doDebug):
    print(' -> site and instrument : ', \
          site['Abbreviation'], \
          instrument['Abbreviation'])

station = site['Abbreviation']

N = instrument['N']
if (args.n0 < 0):
    N0 = instrument['N0']
else:
    N0 = args.n0
if (args.n1 < 0):
    N1 = instrument['N1']
else:
    N1 = args.n1
    
skyFiles = args.sky
laserLog = args.laser
if (laserLog == 'none'):
    laserLog = glob.glob(station + '_lasers_*.txt')
    laserLog = laserLog[0]

if (len(laserLog) < 1):
    print('Cant seem to find laser log file! Does it exist?')
    exit()

laserData = logfile.read_logfile(logfilename = laserLog)
laserSplines = cubic_spline_all_params(laserData)

timeReference = laserSplines['tMid']
laserData['tMid'] = laserSplines['tMid']
laserData['raw_Thickness'] = laserSplines['raw_Thickness']
laserData['raw_DeltaThickness'] = laserSplines['raw_DeltaThickness']
laserData['dtLasers'] = range(10)

firstTime = laserData['times'][0]
lastTime = laserData['times'][-1]

MAX_CCD_TEMP = -55.0 # C
iFlag_CCD_Over_Temp_ = 1

nTimes = len(skyFiles)

logdata = {'times': []}

isFirstFit = True
iImage = 0
useMeans = False

nFiles = len(skyFiles)
mini = np.zeros(nFiles)
maxi = np.zeros(nFiles)

allSkyData = []

for iFile, fname in enumerate(skyFiles):

    # Read in the sky image
    print('Processing sky image : ', fname)
    skyData = FPI.ReadIMG(fname, makeDict = True)
    allSkyData.append(skyData)
    skyImage = skyData['image']
    skyData['timeInS'] = (skyData['LocalTime'] - firstTime).total_seconds()
    #maxi[iFile] = np.percentile(skyImage,99.99)
    #mini[iFile] = np.percentile(skyImage,0.01)
    #if (iFile == 0):
    #    averageSky = skyImage / nFiles
    #else:
    #    averageSky = averageSky + skyImage / nFiles

#miniMean = np.mean(mini)
#maxiMean = np.mean(maxi)

#iMid = int(nFiles/2)
#skyData = allSkyData[iMid]
#
#outFile = 'sky_mean.png'
#fit = fit_sky_image(skyData, laserSplines, instrument, \
#                    N, N0, N1, \
#                    useMeans = useMeans, \
#                    outFile = outFile, \
#                    mini = miniMean, maxi = maxiMean)
#
#nLasers = len(laserData['b0'])
#for i in range(nLasers):
#    laserData['a1'][i] = fit['a1']
#    laserData['a2'][i] = fit['a2']
#    laserData['b0'][i] = fit['b0']
#    laserData['b1'][i] = fit['b1']
#    laserData['b2'][i] = fit['b2']
#laserSplines = cubic_spline_all_params(laserData)


if (doUseConstantAandB):
    nLasers = len(laserData['b0'])
    for i in range(nLasers):
        laserData['a1'][i] = instrument['default_params']['a1']
        laserData['a2'][i] = instrument['default_params']['a2']
        #b0 = 3.6 - 0.6 * i/nLasers
        #b1 = 2.03 - 0.35 * i/nLasers
        #laserData['b0'][i] = b0
        #laserData['b1'][i] = b1
        laserData['b0'][i] = instrument['default_params']['b0']
        laserData['b1'][i] = instrument['default_params']['b1']
        laserData['b2'][i] = instrument['default_params']['b2']
    laserSplines = cubic_spline_all_params(laserData)


nLasers = len(laserData['b0'])
for i in range(nLasers):
    laserData['a1'][i] = instrument['default_params']['a1']
    laserData['a2'][i] = instrument['default_params']['a2']
laserSplines = cubic_spline_all_params(laserData)
    
dtMax = 1800.0

isFirstTime = True

iStep = args.step

for iFile, fname in enumerate(skyFiles):

    currentTime = skyData['LocalTime']
    nFilesAve = 0
    for jFile in range(nFiles):
        dt = np.abs((allSkyData[jFile]['LocalTime'] - currentTime).total_seconds())
        if (dt < dtMax):
            skyImage = allSkyData[jFile]['image']
            if (nFilesAve == 0):
                averageSky = skyImage
            else:
                averageSky = averageSky + skyImage
            nFilesAve = nFilesAve + 1
    averageSky = averageSky / nFilesAve
    miniMean = np.percentile(averageSky, 99.95)
    maxiMean = np.percentile(averageSky, 0.01)

    if (isFirstTime):
        outFile = 'sky_mean.png'
        fit = fit_sky_image(skyData, laserSplines, instrument, \
                            N, N0, N1, \
                            useMeans = useMeans, \
                            outFile = outFile, \
                            mini = miniMean, maxi = maxiMean, \
                            doFitA = doFitAandB, doFitB = doFitAandB, fitAsecond = False)
        #nLasers = len(laserData['b0'])
        #for i in range(nLasers):
        #    laserData['a1'][i] = fit['a1']
        #    laserData['a2'][i] = fit['a2']
        #    laserData['b0'][i] = fit['b0']
        #    laserData['b1'][i] = fit['b1']
        #    laserData['b2'][i] = fit['b2']
        #laserSplines = cubic_spline_all_params(laserData)
        #aAndb = None
        if (doFitAandB):
            aAndb = {}
            aAndb['a1'] = fit['a1']
            aAndb['a2'] = fit['a2']
            aAndb['b0'] = fit['b0']
            aAndb['b1'] = fit['b1']
            aAndb['b2'] = fit['b2']
        else:
            aAndb = None
        #aAndb = {}
        #aAndb['a1'] = 0.08115
        #aAndb['a2'] = -0.0357
        #aAndb['b0'] = 3.5173
        #aAndb['b1'] = 1.9087
        #aAndb['b2'] = -0.5064
        isFirstTime = False
        
    # Read in the sky image
    print('Processing sky image : ', fname)
    skyData = allSkyData[iFile]

    # We only want to include sky images that are within the laser times:
    doFit = True
    if ((skyData['LocalTime'] - firstTime).total_seconds() < 0):
        doFit = False
    if ((lastTime - skyData['LocalTime']).total_seconds() < 0):
        doFit = False

    if (iFile % iStep != 0):
        doFit = False

    if (doFit):
        outFile = fname + '.png'

        #aAndb['a1'] = 0.0
        #aAndb['a2'] = 0.0
        #aAndb['b0'] = 2.75
        #aAndb['b1'] = 1.35
        #aAndb['b2'] = -0.10
        
        fit = fit_sky_image(skyData, laserSplines, instrument, \
                            N, N0, N1, \
                            useMeans = useMeans, \
                            outFile = outFile, \
                            mini = miniMean, maxi = maxiMean, aAndb = aAndb, \
                            doFitA = doFitAandB, doFitB = doFitAandB, fitAsecond = False)
        if (doFitAandB):        
            aAndb['a1'] = fit['a1']
            aAndb['a2'] = fit['a2']
            aAndb['b0'] = fit['b0']
            aAndb['b1'] = fit['b1']
            aAndb['b2'] = fit['b2']
        # save current as and bs to initialize next solve
        logdata['times'].append(skyData['LocalTime'])
        if (isFirstFit):
            for fitvar in fit.keys():
                logdata[fitvar] = np.zeros(nTimes)
            isFirstFit = False
        for fitvar in fit.keys():
            logdata[fitvar][iImage] = fit[fitvar]
        print('  -> LOS V: ', fit['los'])
        print('  -> Temp: ', fit['temperature'])
        iImage = iImage + 1
        
    else:
        print(' -> Skipping sky image, since outside of laser times')

message = os.getcwd()
logfile.write_log(logdata, \
                  fileHeader = site['Abbreviation'] + '_sky', \
                  message = '')
