from numpy import *
from matplotlib import pyplot as plt

def point_mag_to_electrons(mag, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t):
    A = pi*(D/2)**2*(1-obstruct/100) # effective area of the telescope

    z = 90-alt # zenith distance of the object in degrees
    #X = 1/cos(radians(z)) # airmass simple model
    X = 1/sin(radians(alt+244/(165+47*alt**1.1))) # airmass Pickering (2002) formula, alt is in degrees, https://en.wikipedia.org/wiki/Air_mass_(astronomy)
    phi_atm = 10**(C_ext*X/-2.5) # transmissivity of the atmosphere

    cnu = c/clambda # central frequency of the filter

    f_nu = 10**((mag+48.6)/-2.5) # flux unit frequency, in erg s^-1 cm^-2 Hz^-1 : https://en.wikipedia.org/wiki/AB_magnitude
    f_lambda = c/clambda**2*f_nu # flux per unit wavelenght, in erg s^-1 cm^-2 cm^-1  : https://en.wikipedia.org/wiki/AB_magnitude

    E_in = f_lambda * A * t * dlambda * phi_atm * phi_tel * phi_filt * cc # energy received by the CCD chip
    E_1 = cnu*h_Planck # typical energy of one photon
    n_f = E_in/E_1 # number of photons arrived to the CCD
    n_e = n_f*QE # number of electrons released in the CCD
    return n_e

def SB_mag_to_electrons(circular_aperture,size_aperture_arcsec, SBmag, alt, C_ext, D, obstruct, phi_tel, QE, dlambda, clambda, phi_filt, cc, t):
    if circular_aperture: # circular
        area_aperture_arcsec = pi*size_aperture_arcsec**2 
    else: #square
        area_aperture_arcsec = size_aperture_arcsec**2  
    mag_equivalent = SBmag - 2.5 * log10(area_aperture_arcsec)
    n_e = point_mag_to_electrons(mag_equivalent, alt, C_ext, D, obstruct, phi_tel, QE, dlambda, clambda, phi_filt, cc, t)
    return n_e

def calc_SNR(extended_source, circular_aperture, size_aperture_arcsec, used_mag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain,dark_current, readout_noise, dlambda, clambda, phi_filt, cc, t, t1, FL,focal_reduction,pix_size, binning ):
    EFL = FL*focal_reduction # effective focal length of the telescope
    plate_scale = 206265*pix_size/EFL*binning # arcsec per pixel
    rad_aperture_px = size_aperture_arcsec / plate_scale
    if circular_aperture: # circular
        area_aperture_px = pi*rad_aperture_px**2 
    else: #square
        area_aperture_px = rad_aperture_px**2  
    N_frames = t/t1
    try:
        if N_frames<1:
            print('Careful, the number of stacked frames comes out less than one. Adjust t1 or t')
    except:
        pass
    
    if not extended_source:
        #number of electrons from point source
        N_source = point_mag_to_electrons(used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t)
    else:
        #number of electrons from extended source
        N_source = SB_mag_to_electrons(circular_aperture, size_aperture_arcsec, used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t)

    #number of electrons from the sky
    N_sky = SB_mag_to_electrons(circular_aperture, size_aperture_arcsec, SBmag_sky, alt, 0, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t) #C_ext = 0 because sky is not attenuated by the atmosphere
    N_dark = t * dark_current * area_aperture_px * binning**2 #number of electrons from dark current
    N_read = readout_noise**2 * area_aperture_px * N_frames #uncertainty due to the read noise squared
    
    SNR =  N_source/sqrt(N_source+N_sky+N_dark+N_read) # signal to noise ratio
    return SNR


def calc_needed_time(SNR, extended_source, circular_aperture, size_aperture_arcsec, used_mag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain,dark_current, readout_noise,dlambda, clambda, phi_filt, cc,t1, FL,focal_reduction,pix_size,binning ):
    EFL = FL*focal_reduction # effective focal length of the telescope
    plate_scale = 206265*pix_size/EFL*binning # arcsec per pixel
    rad_aperture_px = size_aperture_arcsec / plate_scale
    if circular_aperture: # circular
        area_aperture_px = pi*rad_aperture_px**2 
    else: #square
        area_aperture_px = rad_aperture_px**2  
        
    if not extended_source:
        #number of electrons per second from point source
        N_source1s = point_mag_to_electrons(used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t=1)
    else:
        #number of electrons per second from extended source
        N_source1s = SB_mag_to_electrons(circular_aperture, size_aperture_arcsec, used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t=1)

    #number of electrons from the sky per second
    N_sky1s = SB_mag_to_electrons(circular_aperture, size_aperture_arcsec, SBmag_sky, alt, 0, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t=1)  #C_ext = 0 because sky is not attenuated by the atmosphere
    N_dark1s = dark_current * area_aperture_px * binning**2 #number of electrons from the dark current per second
    N_read1s = readout_noise**2 * area_aperture_px /t1 # effective read noise squared
    t_needed = (SNR/N_source1s)**2*(N_source1s + N_sky1s + N_dark1s+ N_read1s) # time needed to reach the given SNR in seconds

    return t_needed



def calc_saturation_time(FWHM_arcsec, bias_level, extended_source, used_mag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain,dark_current, dlambda, clambda, phi_filt, cc, FL,focal_reduction,pix_size,binning ):
    # Time for saturation of the given source in a *single* frame
    # note : depends a lot on: 1) the shape of the PSF, if for example distorted by imperfect tracking or optical aberrations; 2)whether the center of teh PSF falls on the center of teh pixels or on the border of four pixels, for example
    # This function rather gives a "careful" estimate, i.e. the real time needed for saturation is a few tens of percent longer
    saturation_level = 62e3 # value we consider saturated
    
    EFL = FL*focal_reduction # effective focal length of the telescope
    plate_scale = 206265*pix_size/EFL*binning # arcsec per pixel
    FWHM_px = FWHM_arcsec / plate_scale
        
    if not extended_source: # point source, assumed the Gaussian profile I(r) = I_central*exp(-r**2/(2*sigma**2)), we care about the saturation of the peak 
        N_source1stot = point_mag_to_electrons(used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE,  dlambda, clambda, phi_filt, cc, t=1) #total number of electrons per second from point source
        sigma_px = FWHM_px/(2*sqrt(2*log(2))) # gaussian sigma
        I_central = N_source1stot/(2*pi*sigma_px**2) # central intensity of the gaussian: I_tot = I_central*2*pi*sigma**2
        N_source1s1px = I_central*exp(-1**2/(2*sigma_px**2)) # intensity 1 px off the center
    else: # extended source
        #number of electrons per second from extended source in one pixel
        N_source1s1px = SB_mag_to_electrons(False, plate_scale,used_mag_source, alt, C_ext, D, obstruct, phi_tel, QE, dlambda, clambda, phi_filt, cc, t=1)

    #number of electrons from the SKY per second per pixel
    N_sky1s1px = SB_mag_to_electrons(False, plate_scale, SBmag_sky, alt, 0, D, obstruct, phi_tel, QE, dlambda, clambda, phi_filt, cc, t=1)  #asumed a square pixel, C_ext = 0 because sky is not attenuated by the atmosphere
    N_dark1s1px = dark_current * binning**2 #number of electrons from the dark current per second per pixel

    
    t_saturation = (saturation_level - bias_level) / ((N_source1s1px + N_sky1s1px + N_dark1s1px)/gain)

    return t_saturation




# by Michal Bilek, 27/9/2024



##  !!! CODE USES CGS UNITS !!!



# the results are valid near the zenith on a good clear dark night



## verbal ratings of different S/N ratios : https://www.cfht.hawaii.edu/Instruments/Imaging/Megacam/dietmegacam.html
##        SNR = 5 : Detection - Photometry error = 20%
##        SNR = 7 : Fair detection - Photometry error = 15%
##        SNR = 15 : Good detection - Photometry error = 7%
##        SNR = 25 : Quality photometry - Photometry error = 4%
##        SNR = 100 : High quality photometry - Photometry error = 1% 


### ENTER INPUT PARAMETERS HERE

mag_or_SBmag_source = 14.0 # magnitude of the point source or surface magnitude of an extended object in mag/arcsec^2, in the AB system as if measured above the atmosphere, flat emission spectrum as function of wavelength is assumed 
extended_source = False # True or False, switches between extended and point source
band = 'V'


circular_aperture =  True #True = circular aperture, False = square aperture
size_aperture_arcsec = 3 # 0.39 arcsec/pixel unbinned, size in arcsec of the aperture within which we make the photometric measurement, if circular, this is the radius, if square, then this is the square side.
SNR_goal = 5 # the desired SNR -- if we ask for the time necessary to reach this SNR. For extended sources, to obtain the n-sigma detection limit, use n*sqrt(2).
t = 60 # total integration time in seconds -- if we ask the SNR reached in this time
binning = 1 # CCD binning, 1 or 2 are avaibable

alt = 60 # altitude of the object above the horizon in degrees (not too influential)
t1 = 100 # exposure of a single frame (when stacking, which is assumed by default). Multiple frames influence the total readout noise. 



plot_time_SNR = False # show a plot SNR vs. observing time -- time ranges from zero to twice the time needed to reach the  'SNR_goal' value specified above
save_plot = False # if True, the plot will be saved to a png file instead of displaying, plot_time_SNR must be set to True too
print_input = True # print input values



year = 2024 # year of observation -- takes into account loss of reflectivity of mirrors and a model of the increasing light pollution.
year_of_last_recoating = 2019 # 2019 (as of  2024)

FWHM_arcsec = 1.5 # FWHM of PSF in for the calculation of the saturation time 



### AUTOMATIC LOADING OF INSTRUMENTAL AND SITE PARAMETERS, SPECIFIC FOR MILANKOVIC TELESCOPE, for other telescopes will probably be correct within an order of magnitude

## cc and SBmag_sky measured in 2024, 5 years after mirror recotating, they are empirical calibration constants (we know they work but not why) 
## in 5 years, the transmisivity has decreased to 40% (1 mag), SB magintude of the sky decreased by 0.6-1 mag/arcsec2, 
filters = { 
    'B': [76, 430, 0.11, 20.4], # dlambda, clambda, cc, SBmag_sky (nearly zenith on a good night)
    'V': [96, 530, 0.36, 20.4],
    'R': [103, 650, 0.42, 20.0],
    'I': [283, 900, 0.096, 19.2],
    'L':[277,550, 0.40, 20.7],
    'Halpha': [6.5, 656.28, 0.42, 24], # the last three cc and SBmag_sky are guesses
    'Hcont': [9, 540, 0.36, 20.4],
    'SII': [6.5, 672, 0.42, 24]
    }


D = 1.4 *1e2 # telescope diameter in cm
FL = 11200 *1e-1 #telescope focal length in cm
focal_reduction = 0.65 # reduction factor of the reducer
obstruct = 14 # geometric obstruction of the primary mirror in percent (i.e. 0 = no obstruction, 100 = full obstruction)
phi_tel = 0.8 # total transmisivity of the telescope (fraction of light that will not be lost due to the absorption on the optics)

pix_size = 13.5 *1e-4 # pixel size in cm (1 micron = 1e-4 cm)
QE = 0.9 # quantum efficiency of the CCD chip
gain = 0.95 # (roughly 0.95)  gain of the CCD (electrons per 1 ADU count)
dark_current = 0.0075 # dark current in electrons per second per pixel
readout_noise = 2.9 # radout noise in electrons per pixel
bias_level = 886.7 # bias value -- is almost constant across image

dlambda = filters[band][0] *1e-7 # bandpass width of the filter in cm (1 nm = 1e-7 cm)
clambda = filters[band][1] *1e-7 # central wavelength of the filter in cm (1 nm = 1e-7 cm)


year0 = 2024 # year for when the cc and SBmag_sky constants in the 'filters' variable were measured
att_per_year = (10**(1./-2.5))**(1./5) # loss of telescope transmitance per year: 1 magnitude per 5 years (degrading of mirror coating, dust, ...)
years_since_recoating = year - year_of_last_recoating
cc = filters[band][2]*att_per_year**(-5+years_since_recoating) # calibration coeffitient to correct for the uncertain estimates of all parameters, can probably vary with the conditions of teh atmosphere, dust on the instruments, etc..., When cc in the 'filters' variable was measured, it was 5 years after recoating


SBmag_sky_increment = 0.6/5 # 0.6-1 magnitude/arcsec2 per 5 years
SBmag_sky_corr = (year-year0)*SBmag_sky_increment
SBmag_sky = filters[band][3]-SBmag_sky_corr# surface magnitude of the sky in mag/arcsec^2. The SQM reading has a special wide band filter: http://unihedron.com/projects/darksky/sqmreport_v1p4.pdf ,  Note: strongly depends on filter: https://www.ing.iac.es/Astronomy/observing/conditions/skybr/skybr.html

if binning not in [1,2]:
    print('careful, INCORRECT BINNING, only binning = 1 or 2 is available at the Andor IKon camera')


# legacy constants, do not change, were calibrated through cc and SBmag_sky
phi_filt = 1 # mean transmisivity of the filter over the bandpass (1 = perfect rectangular filter)
C_ext = 0.15 # extinction coefficient, m = m0+C_ext*X, where X is the airmass, m0  is the magnitude above the atmosphere and m observed, example values in : https://www.raa-journal.org/issues/all/2013/v13n4/202203/P020220525470551977861.pdf and https://articles.adsabs.harvard.edu//full/1999BASI...27..601M/0000605.000.html


# physical constants
c = 2.99792458e10 # speed of light in cm/s
h_Planck = 6.62607015e-27 # Planck's constant in erg*s



##### PRINT ENTERED VALUES
if print_input:
    print('---input---')
    if extended_source:
        print('EXTENDED source,', band, '= {:.3g}'.format(mag_or_SBmag_source), 'mag/arcsec2')
    else:
        print('POINT source,', band,'= {:.3g}'.format(mag_or_SBmag_source), 'mag')

    if circular_aperture:
        print('CIRCULAR aperture, radius', '{:.3g}'.format(size_aperture_arcsec), 'arcsec')
    else:
        print('SQUARE aperture, side', '{:.3g}'.format(size_aperture_arcsec), 'arcsec')

    print('desired SNR =', '{:.3g}'.format(SNR_goal))
    print('evaluate SNR reached in:', '{:.3g}'.format(t),'s  = ','{:.3g}'.format(t/60), 'min  = ', '{:.3g}'.format(t/3600), 'h'  )
    print('BINNING', '{:d}'.format(binning))
    print('YEAR', '{:.1f}'.format(year))
    print('fwhm =', '{:.3g}'.format(FWHM_arcsec), 'arcsec')
    print('\n---results---')

    

    
#### CALCULATIONS START HERE



t_needed = calc_needed_time(SNR_goal, extended_source, circular_aperture, size_aperture_arcsec, mag_or_SBmag_source ,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain,dark_current, readout_noise, dlambda, clambda, phi_filt, cc,t1, FL,focal_reduction,pix_size,binning )
print('Time needed to reach the desired S/N: ', '{:.3g}'.format(t_needed), 's  = ','{:.3g}'.format(t_needed/60), 'min  = ', '{:.3g}'.format(t_needed/3600), 'h' )

SNRres = calc_SNR(extended_source, circular_aperture, size_aperture_arcsec, mag_or_SBmag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain, dark_current, readout_noise, dlambda, clambda, phi_filt, cc, t, t1,FL,focal_reduction,pix_size,binning )
print('SNR reached in the given observing time: ', '{:.3g}'.format(SNRres))

t_saturation = calc_saturation_time(FWHM_arcsec, bias_level, extended_source, mag_or_SBmag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain,dark_current, dlambda, clambda, phi_filt, cc, FL,focal_reduction,pix_size,binning )
print('Time to reach CCD saturation : ', '{:.3g}'.format(t_saturation),'s  = ','{:.3g}'.format(t_saturation/60), 'min  = ', '{:.3g}'.format(t_saturation/3600), 'h'  )


if plot_time_SNR:
    if save_plot:
        import os
        import matplotlib
        cwd = os.getcwd()  # current working directory
        plt.rcParams["savefig.directory"] = cwd
        matplotlib.use('Agg') # set noninteractive display
        
    tv = linspace(t_needed/10000,t_needed*2, 100)
    SNRv = calc_SNR(extended_source, circular_aperture, size_aperture_arcsec, mag_or_SBmag_source,  SBmag_sky, alt, C_ext, D, obstruct, phi_tel, QE, gain, dark_current, readout_noise, dlambda, clambda, phi_filt, cc, tv, t1, FL,focal_reduction,pix_size,binning )
    plt.plot(tv, SNRv)
    plt.axvline(t_needed, ls = '--', c = 'k')
    plt.axhline(SNR_goal, ls = '--', c = 'k')
    plt.xlabel('t [s]')
    plt.ylabel('S/N')
    
    
    if save_plot: # save plot now
        file = cwd+'/ETC_plot.png'
        plt.savefig(file)
        print('plot saved to:', file)
    else: # show plot instead
        plt.show()

