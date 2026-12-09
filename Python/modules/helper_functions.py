#!/usr/bin/env python

#import matplotlib
#matplotlib.use('AGG')

import numpy as np
import os
import datetime
import fpiinfo
import glob
import FPI
#import multiprocessing as mp

# -----------------------------------------------------------------------------
#
# -----------------------------------------------------------------------------

def calc_fringe_and_diff(allParams):

    params = allParams['params']
    r = allParams['r']
    measuredFringes = allParams['measuredFringes']
    paramVar = allParams['paramVar']
    paramValue = allParams['paramValue']
    isLaser = allParams['isLaser']
    instrument = allParams['instrument']
    convMatrix = allParams['convMatrix']
    
    if (len(paramVar)):
        params[paramVar].value = paramValue
    else:
        params[paramVar].value = 0.0

    if (isLaser):
        fringe = FPI.Laser_FringeModel(params, r)
    else:
        # Set up the forward model
        L = 301
        lam0 = instrument['lam0']
        last_lamc = lam0 # nominal value of line center

        #if (convMatrix):
        #    A_1D = convMatrix['A_1D']
        #    lamvec = convMatrix['lamvec']
        #else:
        A_1D, lamvec = FPI.get_conv_matrix_1D(params, \
                                              r, \
                                              L, \
                                              lam0)
        fringe = FPI.Sky_FringeModel(params, \
                                     r, \
                                     lamvec, \
                                     A_1D)

    debiasedMeasured = measuredFringes - np.min(measuredFringes)
    debiasedFringe = fringe - np.min(measuredFringes)

    diff = np.abs(debiasedFringe - debiasedMeasured)
    
    rms = np.mean(diff**2)
    #cc = np.corrcoef(fringe, measuredFringes)[0, 1]
    #print('  -> ', paramVar, ' (val, rms) : ', params[paramVar].value, rms)

    data = {'rms': rms,
            'val': paramValue}
    
    return data

# -----------------------------------------------------------------------------
# paramDelta is the half-window to search through
# -----------------------------------------------------------------------------

def sweep_fitter(params, r, measuredFringes, \
                 paramVar, paramMean, paramDelta, nPts, \
                 isLaser = True, instrument = None, \
                 convMatrix = None):

    rmss = np.zeros(nPts)
    ccs = np.zeros(nPts)
    dP = paramDelta * 2 / (nPts-1) 
    
    dPs = np.arange(-(nPts-1)/2, (nPts-1)/2 + 1, 1) * dP
    vals = paramMean + dPs
    # this is stupid, but I think that it may work:
    allParams = []
    for val in vals:
        allParams.append( {'params': params,
                           'r': r,
                           'measuredFringes': measuredFringes,
                           'paramVar': paramVar, \
                           'paramValue': val, \
                           'isLaser': isLaser, \
                           'instrument': instrument, \
                           'convMatrix': convMatrix} )
                           
    #with mp.Pool() as pool:
    #    allData = pool.map(calc_fringe_and_diff, allParams)
    # xxx
    allData = []
    for params in allParams:
        data = calc_fringe_and_diff(params)
        allData.append(data)
        #allData = calc_fringe_and_diff(allParams)
    
    rmssUn = np.zeros(nPts)
    valsUn = np.zeros(nPts)
    for i, data in enumerate(allData):
        rmssUn[i] = data['rms']
        valsUn[i] = data['val']

    for i, data in enumerate(allData):
        i_ = np.argmin(valsUn)
        rmss[i] = rmssUn[i_]
        #print('  --> Sorting : ', i, valsUn[i_], rmss[i])
        valsUn[i_] = 1e32
        
    iCC = np.argmax(ccs)
    iRMS = np.argmin(rmss)
    range = (np.max(rmss) - np.min(rmss))/np.mean(rmss)
    print('   -> Best RMS & range (', paramVar, '): ', rmss[iRMS], iRMS, range)
    results = {
        'var' : paramVar,
        'values' : vals,
        'errorRange': range,
        'bestCC': ccs[iCC],
        'bestRMS': rmss[iRMS],
        'iCC': iCC,
        'iRMS': iRMS,
        'bestValueCC': vals[iCC],
        'bestValueRMS': vals[iRMS]}

    return results

# -----------------------------------------------------------------------------
# 
# -----------------------------------------------------------------------------

def modify_div(nPts, iLoc, oldDiv):

    newDiv = oldDiv
    iHalf = nPts/2
    r = np.abs(iHalf - iLoc) / iHalf
    if (r < 0.5):
        newDiv = newDiv * 2.0
    if (r < 0.15):
        newDiv = newDiv * 2.0
    if (r > 0.8):
        newDiv = newDiv / 2.0
    #print('   --> newdiv : ', newDiv)
    return newDiv
    
# -----------------------------------------------------------------------------
# 
# -----------------------------------------------------------------------------

def fit_t(params, t0, dt0, r, measuredFringes, nC, \
                 isLaser = True, instrument = None, \
                 convMatrix = None):

    paramsIn = params
    
    iTry = 0
    nPts = 51
    t_ = 't'
    t = t0
    
    div = 4.0
    threshold = 129.0
    while (div < threshold):
        dt = dt0/div
        print(' -> Results at iTry = ', iTry, t, dt)
        # Get best val for a1 first:
        results = sweep_fitter(paramsIn, r, measuredFringes, t_, t, dt, nPts)
        t = results['bestValueRMS']
        rms = results['bestRMS']
        paramsIn[t_].value = t

        div = modify_div(nPts, results['iRMS'], div)
        print('    -> t : ', t, rms, results['errorRange'], div)
        if (results['errorRange'] < 0.01):
            div1 = threshold
        iTry = iTry + 1
        
    return t

# -----------------------------------------------------------------------------
# 
# -----------------------------------------------------------------------------

def fit_as(params, r, measuredFringes, \
                 isLaser = True, instrument = None, \
                 convMatrix = None):

    paramsIn = params
    
    iTry = 0
    nPts = 11
    a1_ = 'a1'
    a2_ = 'a2'
    a1 = paramsIn[a1_]
    a2 = paramsIn[a2_]

    div1 = 4.0
    div2 = 4.0
    threshold = 129
    while ((div1 < threshold) or (div2 < threshold)):
        print(' -> Results at iTry, div1, div2 = ', iTry, div1, div2)
        # Get best val for a1 first:
        if (div1 < threshold):
            results = sweep_fitter(paramsIn, \
                                   r, \
                                   measuredFringes, \
                                   a1_, \
                                   a1, \
                                   0.1/div1, \
                                   nPts, \
                                   isLaser = isLaser, instrument = instrument, \
                                   convMatrix = convMatrix)
            
            a1 = results['bestValueRMS']
            rms1 = results['bestRMS']
            paramsIn[a1_].value = a1
            div1 = modify_div(nPts, results['iRMS'], div1)
            print('    -> a1 : ', a1, rms1, results['errorRange'], div1)
            if (results['errorRange'] < 0.01):
                div1 = threshold
    
        if (div2 < threshold):
            # Get best val for a1 first:
            results = sweep_fitter(paramsIn, \
                                   r, \
                                   measuredFringes, \
                                   a2_, \
                                   a2, \
                                   0.1/div2, \
                                   nPts, \
                                   isLaser = isLaser, instrument = instrument, \
                                   convMatrix = convMatrix)
            a2 = results['bestValueRMS']
            rms2 = results['bestRMS']
            print('    -> a2 : ', a2, rms2, results['errorRange'], div2)
            paramsIn[a2_].value = a2
            div2 = modify_div(nPts, results['iRMS'], div2)
            if (results['errorRange'] < 0.01):
                div2 = threshold
                
        iTry = iTry + 1

    return a1, a2

# -----------------------------------------------------------------------------
# 
# -----------------------------------------------------------------------------

def fit_bs(params, r, measuredFringes, \
                 isLaser = True, instrument = None, \
                 convMatrix = None):

    paramsIn = params
    
    iTry = 0
    nPts = 11
    b1_ = 'b0'
    b2_ = 'b1'
    b3_ = 'b2'
    b1 = paramsIn[b1_]
    b2 = paramsIn[b2_]
    b3 = paramsIn[b3_]

    div1 = 1.0
    div2 = 1.0
    div3 = 1.0
    threshold = 33
    while ((div1 < threshold) and (div2 < threshold) and (div3 < threshold)):
        print(' -> Results at iTry = ', iTry)
        # Get best val for b0 first:
        results = sweep_fitter(paramsIn, \
                               r, \
                               measuredFringes, \
                               b1_, \
                               b1, \
                               0.1/div1, \
                               nPts, \
                               isLaser = isLaser, instrument = instrument, \
                               convMatrix = convMatrix)
        b1 = results['bestValueRMS']
        rms1 = results['bestRMS']
        paramsIn[b1_].value = b1
        div1 = modify_div(nPts, results['iRMS'], div1)
        print('    -> b1 : ', b1, rms1, results['errorRange'], div1)
        if (results['errorRange'] < 0.01):
            div1 = threshold
    
        # Get best val for b2 second:
        results = sweep_fitter(paramsIn, \
                               r, \
                               measuredFringes, \
                               b2_, \
                               b2, \
                               0.1/div2, \
                               nPts, \
                               isLaser = isLaser, instrument = instrument, \
                               convMatrix = convMatrix)
        b2 = results['bestValueRMS']
        rms2 = results['bestRMS']
        paramsIn[b2_].value = b2
        div2 = modify_div(nPts, results['iRMS'], div2)
        print('    -> b2 : ', b2, rms2, results['errorRange'], div2)
        if (results['errorRange'] < 0.01):
            div2 = threshold

        # Get best val for b3 third:
        results = sweep_fitter(paramsIn, \
                               r, \
                               measuredFringes, \
                               b3_, \
                               b3, \
                               0.1/div3, \
                               nPts, \
                               isLaser = isLaser, instrument = instrument, \
                               convMatrix = convMatrix)
        b3 = results['bestValueRMS']
        rms3 = results['bestRMS']
        paramsIn[b3_].value = b3
        div3 = modify_div(nPts, results['iRMS'], div3)
        print('    -> b3 : ', b3, rms3, results['errorRange'], div3)
        if (results['errorRange'] < 0.01):
            div3 = threshold
        iTry = iTry + 1

    return b1, b2, b3

# ----------------------------------------------------------------------
# This is for removing hotspots from the image, not used by default
# ----------------------------------------------------------------------

def remove_hotspots(image):

    newImage = image

    std = np.std(newImage)
    med = np.median(newImage)
    accMax = med + 10.0 * std
    actMax = np.max(newImage)

    if (accMax < actMax):
        print(' -> Removing hot pixels: ')
        print('   -> Acceptable max : ',accMax)
        print('   -> Actual max     : ',np.max(newImage))
        print('   -> replaced %d pixels' % len(newImage[newImage > accMax]))
        newImage[newImage > accMax] = med

    return newImage

# -------------------------------------------------------------------
# This gives the axes for multi-row, but single column plots.
# Inputs:
#    - figIn: this is the figure (e.g., fig = plt.figure(figsize=(10, 10)))
#    - nPlots: number of plots in total
#    - yBottom: space desired below the bottom plot
#    - yTop: space desired above the top plot
#    - yBuffer: space desired between each plot
# Optional Inputs:
#    - xLeft: space desired to the left of the plots
#    - xRight: space desired to the right of the plots
# Outputs:
#    - ax: array of axes
# -------------------------------------------------------------------
    
def get_axes_one_column(figIn,
                        nPlots,
                        yBottom,
                        yTop,
                        yBuffer,
                        xLeft = 0.11,
                        xRight = 0.02):
    
    # plot size in y direction:
    ySize = (1.0 - yBottom - yTop) / nPlots - yBuffer * (nPlots - 1) / nPlots
    xSize = 1.0 - xLeft - xRight
    
    ax = []
    for iPlot in range(nPlots):
        # I want to reverse this, so that 0 is the top plot:
        i = nPlots - iPlot - 1
        ax.append(fig.add_axes([xLeft,
                                yBottom + i * (ySize + yBuffer),
                                xSize,
                                ySize]))
    
    return ax

# --------------------------------------------------------------------
# convert YYYYMMDD_HHMMSS to a datetime
# --------------------------------------------------------------------

def convert_string_to_datetime(sTime):
    ye = int(sTime[0:4])
    mo = int(sTime[5:7])
    da = int(sTime[8:10])
    hr = int(sTime[11:13])
    mi = int(sTime[14:16])
    se = int(sTime[17:19])
    time = datetime.datetime(ye, mo, da, hr, mi, se)
    return(time)
    
# --------------------------------------------------------------------
# Get the station and instrument descriptions from the current
# working directory.
# This assumes a directory name that is: /something/stat/YYYYMMDD
# if this is changed, this code needs to change.
# --------------------------------------------------------------------

def get_station_info_from_directory(doDebug = False):

    cwd = os.getcwd()

    if (doDebug):
        print(cwd)
    cwdArray = cwd.split('/')
    ymd = cwdArray[-1]
    site_name = cwdArray[-2]
    date = datetime.datetime(int(ymd[0:4]), int(ymd[4:6]), int(ymd[6:8]))
    
    # Import the site information
    site = fpiinfo.get_site_info(site_name, date)

    # These are UM systems. Need to edit this:
    if (site_name == 'abi'):
        instr_name = 'minime08'
    if (site_name == 'aak'):
        instr_name = 'minime29'
    if (site_name == 'kev'):
        instr_name = 'minime28'
    
    # Import the instrument information
    instrument = fpiinfo.get_instr_info(instr_name, date)

    return site, instrument

# --------------------------------------------------------------------
# Get a list of all of the laser images in a given directory
# --------------------------------------------------------------------

def get_all_laser_images(direc = '.', doDebug = False):
    '''
    Return all laser images in the specified directory, as a list of strings.
    Laser images are those of the following forms:

    L20091103001.img
    UAO_L_20091103_210000_001.img
    UAO_L_20221129_074314.hdf5

    Return empty list if none are found.
    '''

    fns_1 = glob.glob(direc + '/L[0-9]*.img')
    fns_2 = glob.glob(direc + '/*_L_*.img')
    fns_3 = glob.glob(direc + '/*_L_*.hdf5')

    return sorted(fns_1 + fns_2 + fns_3)


# --------------------------------------------------------------------
# Load the database for the given station
# --------------------------------------------------------------------

def load_database(datadir, site):
    
    dbFile = datadir + '/' + site + '/database/' + site + '_db.nc'
    if (not os.path.exists(dbFile)):
        print('Can not find database file. Creating empty DB.')
        lasers = {'times': [],
                  'cx' : [],
                  'cy' : []}
    else:
        # going to have to make a reader function here:
        db = {}
    return db


