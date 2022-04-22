__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
import stereoid.oceans.inversion.wave_spectra_inversion as wav_inv
from stereoid.oceans.forward_models import SAR_spectra as SAR_model


# this method calls the pre-processing methods in wave_spectra_inversion in the right order to get spectral moments for the peaks
def spectral_preprocessing(cr_spec, cr_spec_wind, kx, ky, Nm, swell_lim=2*np.pi/150, filt_abs=[3,5,2,2], filt_comp=[3,3,3,3]):
    """

    Parameters
    ----------
    cr_spec: cross-spectra
    cr_spec_wind: model wind correction (cross-)spectra
    kx: cross-track wave number
    ky: along-track wave number
    Nm: order of
    swell_lim: maximum swell wave number
    filt_abs: filtering setting for absolute cross-spectra (for peak detection) [sigma_x,sigma_y,nx,ny]
    filt_comp: filtering setting for complex cross-spectra (for peak detection) [sigma_x,sigma_y,nx,ny]

    Returns
    -------
    spectral_moments: dictionary of moments, variances and moment arms for the six spectra
    """

    # apply wind-wave correction
    spec_corr = wav_inv.apply_wind_wave_correction( cr_spec, cr_spec_wind )

    # crop the wave spectra
    spec_crop, kx_sh, ky_sh = wav_inv.crop_spec( spec_corr, kx, ky, kx_lim = swell_lim * 2, ky_lim = swell_lim * 2 )

    # filter the spectra
    spec_filt = wav_inv.filter_Gauss( spec_crop, filt_abs[0], filt_abs[1], nx = filt_abs[2], ny = filt_abs[2] )

    # crop cross-spectra, but keep complex values
    cr_spec_crop, kx_sh, ky_sh = wav_inv.crop_spec( cr_spec, kx, ky, kx_lim = swell_lim * 2, ky_lim = swell_lim * 2,
                                                    abso = 0 )

    # filter cross-spectra, but keep complex values
    cr_spec_filt = wav_inv.filter_Gauss( cr_spec_crop, filt_comp[0], filt_comp[1], nx = filt_comp[2], ny = filt_comp[3], abso = 0 )

    # find swell peaks
    spec_peaks, swell_flag = wav_inv.swell_peaks_rough( spec_filt, cr_spec_filt, kx_sh, ky_sh, 7 )

    # mask spec
    spec_mask = wav_inv.spec_mask( spec_filt, spec_peaks, kx_sh, ky_sh, kmax = swell_lim )

    # compute spectral moments
    spectral_moments = wav_inv.compute_spectral_moments( spec_mask, spec_peaks, kx_sh, ky_sh, ord = Nm )

    return spectral_moments

# compute all six cut-offs
def compute_cutoffs(cr_spec,kx,ky,S1_angles,HA_angles,HB_angles,vtx_h,wts_h,vtx_t,wts_t):
    """

    Parameters
    ----------
    cr_spec
    kx
    ky
    S1_angles
    HA_angles
    HB_angles
    vtx_h
    wts_h
    vtx_t
    wts_t

    Returns
    -------
    cut_off: dictionary with six cut-offs
    """

    cut_off=np.zeros(6)
    cut_off[ 0 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'S1' ][ 'V' ], kx, ky, S1_angles )
    cut_off[ 3 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'S1' ][ 'H' ], kx, ky, S1_angles )
    cut_off[ 4 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'HA' ][ 'M' ], kx, ky, HA_angles, vtx = vtx_h,
                                                            wts = wts_h )
    cut_off[ 1 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'HA' ][ 'm' ], kx, ky, HA_angles, vtx = vtx_h,
                                                            wts = wts_h )
    cut_off[ 5 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'HB' ][ 'M' ], kx, ky, HB_angles, vtx = vtx_t,
                                                            wts = wts_t )
    cut_off[ 2 ], macs_temp = SAR_model.cutoff_and_macs( cr_spec[ 'HB' ][ 'm' ], kx, ky, HB_angles, vtx = vtx_t,
                                                            wts = wts_t )

    return cut_off


# this method fits a model that connects spectral moments to swell parameters
# it used Na iterations to find the 'best' set of spectral moments to be used
# the idea is that we run this method for a set of spectra at one incident angle
# after that we estimate models using the same spectral moments for other incident angles
# this can be done with the function 'get_model_parameters'
# FIXME: NoM, Na and NoM_co should become vectors
def get_model(y, spectral_moments, cut_off, pols=[0,4,5],Nm=3,NoM=4,NoM_co=3,Na=50):
    """

    Parameters
    ----------
    y: swell parameters
    spectral_moments: dictionary of spectral moments
    cut_off: set of cut_offs
    pols: polarizations (sats,pols per sat) to be used (indices)
    Nm: maximum order of the moments
    NoM: number of unweighted moments
    NoM_co: number of moments weighted with the cut-off
    Na: attemps to fit a model

    Returns
    -------
    xhat
    yhat
    ehat
    varN: rms**2 of residuals * N
    dof
    I: indices of moments to be used
    I2: indices of moments weighted by the cut-off to be used
    """


    # create some lists for output
    I = np.empty( shape = len( y ) ).tolist()
    I2 = np.empty( shape = len( y ) ).tolist()
    xhat = np.empty( shape = len( y ) ).tolist()
    yhat = np.empty( shape = len( y ) ).tolist()
    ehat = np.empty( shape = len( y ) ).tolist()
    dof = np.zeros( len( y ), dtype = int )
    varN = np.zeros( len( y ) )

    for i in range( 0, len( y ) ):
        xhat[ i ], yhat[ i ], ehat[ i ], varN[ i ], dof[ i ], I[ i ], I2[ i ] = wav_inv.find_best_fit( y[ i ],
                                                                                                        spectral_moments,
                                                                                                        cut_off,
                                                                                                        pols = pols,
                                                                                                        Nm = Nm,
                                                                                                        NoM = NoM,
                                                                                                        NoM_co = NoM_co,
                                                                                                        Na = Na )


    return xhat, yhat, ehat, varN, dof, I, I2

# if the spectral moments to be used are already known ('get_model'), you can regress with this function
def get_model_parameters(y, moments, spectral_moments, cut_off,I,I2,pols=[0,4,5],Nm=3):
    """

    Parameters
    ----------
    y: these are the wave parameters, if they are known from other sources, otherwise just enter a dummy
    moments: list of moment names
    spectral_moments
    cut_off
    I
    I2
    xhat
    pols
    Nm

    Returns
    -------
    yhat: the estimated wave parameters
    ehat: residuals (only if 'y' is not a dummy)
    varN: rms**2 of residuals * N
    dof: degrees-of-freedom
    """

    Ns=len(y[0])
    yhat = np.empty( shape = len( y ) ).tolist()
    xhat = np.empty( shape = len( y ) ).tolist()
    ehat = np.empty( shape = len( y ) ).tolist()
    dof = np.zeros( len( y ), dtype = int )
    varN = np.zeros( len( y ) )
    for i in range( 0, len( y ) ):
        A = wav_inv.construct_model( moments, spectral_moments, cut_off, pols, Nm, Ns, I[ i ], I2[ i ] )
        xhat[ i ], yhat[ i ], ehat[ i ], varN[ i ], dof[ i ] = wav_inv.estimate_model_parameters( y, A )

    return xhat, yhat, ehat, varN, dof


# this is the forward application of the model to estmimate the wave parameters
def estimate_wave_parameters(y, moments, spectral_moments, cut_off,I,I2,xhat,pols=[0,4,5],Nm=3):
    """

    Parameters
    ----------
    y: these are the wave parameters, if they are known from other sources, otherwise just enter a dummy (with correct length)
    moments: list of moment names
    spectral_moments
    cut_off
    I
    I2
    xhat
    pols
    Nm

    Returns
    -------
    yhat: the estimated wave parameters
    ehat: residuals (only if 'y' is not a dummy)
    varN: rms**2 of residuals * N
    dof: degrees-of-freedom
    """

    Ns=len(y[0])
    yhat = np.empty( shape = len( y ) ).tolist()
    ehat = np.empty( shape = len( y ) ).tolist()
    dof = np.zeros( len( y ), dtype = int )
    varN = np.zeros( len( y ) )
    for i in range( 0, len( y ) ):
        A = wav_inv.construct_model( moments, spectral_moments, cut_off, pols, Nm, Ns, I[ i ], I2[ i ] )
        yhat[ i ], ehat[ i ], varN[ i ], dof[ i ] = wav_inv.apply_model( A, xhat[ i ][ 0 ], y[ i ] )

    return yhat, ehat, varN, dof