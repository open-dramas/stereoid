__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
import glob
import pickle
from stereoid.oceans.forward_models import SAR_spectra as SAR_model
from stereoid.oceans import ObsGeoAngles
from stereoid.oceans.forward_models.wrappers import interp_weights as griddata_step1
import stereoid.oceans.inversion.wave_spectra_inversion as wav_inv
import stereoid.oceans.tools.spectrum_tools as spectrum_tools



# this method generates the full model with incidence angle dependence for the wave-spectra inversion
def wave_spectra_model(spec_folder,ref_inc,incs,obs_geo, Nm=3, Np = 6, scene_size = 5000, dx=5, dy=16, ref_inc_only=True):
    """

    Parameters
    ----------
    spec_folder
    ref_inc
    incs
    obs_geo
    Nm
    Np
    scene_size
    dx
    dy
    ref_inc_only: boolean, if it is true, we will compute the model only for one incident angle

    Returns
    -------
    xhat_inc: list of model parameters for each model incident for all incident angles
    var_inc: list of variances of residuals for each model incident for all incident angles
    """

    # get reference incident angle files
    # FIXME: this is turned off for testing
    infolder = spec_folder# + str(ref_inc)
    Ns = len( glob.glob1( infolder, "crspec_wind*" ) )

    # create a spectral grid
    kx, ky, k, omega, phi, dks = spectrum_tools.wave_number_grids_sar( scene_size, dx = dx, dy = dy )

    # observation geometries and auxiliary information
    vtx_h, wts_h, vtx_t, wts_t, HA_angles, HB_angles, S1_angles = obs_geo_aux( obs_geo, ref_inc, kx, ky )

    # wave parameter vectors
    g=9.81
    phi_w = np.zeros( Ns )
    u10 = np.zeros( Ns )
    IWA = np.zeros( Ns )
    Hs_s = np.zeros( Ns )
    phi_s = np.zeros( Ns )
    k_s = np.zeros( Ns )
    sigma_phi = np.zeros( Ns )
    sigma_f = np.zeros( Ns )

    # spectral parameters and cut_offs
    moments = [ "K", "Kx", "Ky", "K_rel", "phi_rel", "var", "M", "Mx", "My" ]
    spectral_moments = { "K": np.zeros( (Np, Nm, Ns) ), "Kx": np.zeros( (Np, Nm, Ns) ), "Ky": np.zeros( (Np, Nm, Ns) ),
                         "K_rel": np.zeros( (Np, Nm, Ns) ), "phi_rel": np.zeros( (Np, Nm, Ns) ),
                         "var": np.zeros( (Np, Ns) ),
                         "M": np.zeros( (Np, Nm, Ns) ), "Mx": np.zeros( (Np, Nm, Ns) ), "My": np.zeros( (Np, Nm, Ns) ) }
    cut_off = np.zeros( (6, Ns) )

    ########### step 1: generate the model for a reference incident angle ###########
    for i in range( 0, Ns ):
        k = k + 1
        if np.mod( i, 10 ) == 0:
            print( i / Ns * 100 )

        # read in data
        cr_spec, cr_spec_wind=read_spectra(infolder,i)
        phi_w[i],u10[i],IWA[i],Hs_s[i],phi_s[i],k_s[i],sigma_phi[i],sigma_f[i]= read_wavespectrum_params( infolder, i )

        # estimate cutoffs
        cut_off[ :, i ] = compute_cutoffs( cr_spec, kx, ky, S1_angles, HA_angles, HB_angles, vtx_h, wts_h,
                                                     vtx_t, wts_t )

        # compute spectral moments
        spec_mom_temp = spectral_preprocessing( cr_spec, cr_spec_wind, kx, ky, Nm )

        # store spectral moments
        for j in range( 0, len( moments ) ):
            if moments[ j ] == 'var':
                spectral_moments[ moments[ j ] ][ :, i ] = spec_mom_temp[ moments[ j ] ][ : ]
            else:
                spectral_moments[ moments[ j ] ][ :, :, i ] = spec_mom_temp[ moments[ j ] ][ :, : ]

    # FIXME: this stuff is now hardcoded, but should be changed
    pols = [ 0, 4, 5 ]  # select polarizations
    NoM = 4  # select 'x' number of moments
    NoM_co = 2  # select 'Y' number of moments with cutoff weighting
    Na = 50  # number of attemps
    y = [ k_s * np.cos( phi_s ), k_s * np.sin( phi_s ), k_s * 1.0, np.cos( phi_s ), np.sin( phi_s ), sigma_f ** 2,
          sigma_phi ** 2, Hs_s ** 2 ]

    # get the model for the reference spectra
    xhat, yhat, ehat, varN, dof, I, I2 = get_model( y, spectral_moments, cut_off, pols = pols, Nm = Nm,
                                                              NoM = NoM, NoM_co = NoM_co, Na = Na )

    # save the model and the normalized variance to a list
    xhat_inc = np.empty( shape = len( y ) ).tolist()
    var_inc = np.empty( shape = len( y ) ).tolist()
    y_inc = np.empty( shape = len( y ) ).tolist()
    yhat_inc = np.empty( shape = len( y ) ).tolist()
    for i in range( 0, len( xhat ) ):
        xhat_inc[ i ] = xhat[ i ][ 0 ]
        var_inc[ i ] = varN[ i ] /dof[ i ]
        y_inc[ i ] = y[ i ]
        yhat_inc[ i ] = yhat[ i ]

    ########### step 2: expand the model for other incident angles ###########
    # FIXME: this second part, not rigorously checked
    """
    if ref_inc_only == False:
        for l in range(0,len(incs)):

            # folder with spectra at incidence angle incs[l]
            infolder = spec_folder + str( incs[l] ) + '/'
            Ns = len( glob.glob1( infolder, "crspec_wind*" ) )
            for i in range( 0, Ns ):
                k = k + 1
                if np.mod( i, 10 ) == 0:
                    print( i / Ns * 100 )

                # read in data
                cr_spec, cr_spec_wind=read_spectra(infolder,i)
                phi_w[i],u10[i],IWA[i],Hs_s[i],phi_s[i],k_s[i],sigma_phi[i],sigma_f[i]= read_wavespectrum_params( infolder, i )

                # estimate cutoffs
                cut_off[ :, i ] = compute_cutoffs( cr_spec, kx, ky, S1_angles, HA_angles, HB_angles, vtx_h, wts_h,
                                                   vtx_t, wts_t )

                # compute spectral moments
                spec_mom_temp = spectral_preprocessing( cr_spec, cr_spec_wind, kx, ky, Nm )

                # store spectral moments
                for j in range( 0, len( moments ) ):
                    if moments[ j ] == 'var':
                        spectral_moments[ moments[ j ] ][ :, i ] = spec_mom_temp[ moments[ j ] ][ : ]
                    else:
                        spectral_moments[ moments[ j ] ][ :, :, i ] = spec_mom_temp[ moments[ j ] ][ :, : ]


        # get the model for the reference spectra
        y = [ k_s * np.cos( phi_s ), k_s * np.sin( phi_s ), k_s * 1.0, np.cos( phi_s ), np.sin( phi_s ), sigma_f ** 2,
              sigma_phi ** 2, Hs_s ** 2 ]
        xhat, yhat, ehat, varN, dof=get_model_parameters(y, moments, spectral_moments, cut_off,I,I2,pols=pols,Nm=Nm)

        # save the model and the normalized variance to a list
        for i in range( 0, len( xhat ) ):
            xhat_inc[ i ] = np.column_stack((xhat_inc[ i ],xhat[ i ][ 0 ]))
            var_inc[ i ] = np.append( var_inc[ i ],varN[ i ] /dof[ i ] )
            y_inc[ i ] = np.column_stack((y_inc[ i ],y[ i ]))
            yhat_inc[ i ] = np.column_stack((yhat_inc[ i ],yhat[ i ]))
            
    """

    return xhat_inc, var_inc, y_inc, yhat_inc, I, I2

def read_spectra(infolder,i):
    """

    Parameters
    ----------
    infolder: assumes that the spectra and the 'wind-correction' spectrum are in the same folder
    i: file number

    Returns
    -------

    """
    # read in data
    fn = infolder + 'crspec_' + f"{i + 1:03d}" + '.npy'
    file1 = open( fn, 'rb' )
    cr_spec = pickle.load( file1 )
    file1.close()
    fn = infolder + 'crspec_wind_' + f"{i + 1:03d}" + '.npy'
    file2 = open( fn, 'rb' )
    cr_spec_wind = pickle.load( file2 )
    file2.close()

    return cr_spec, cr_spec_wind

def read_wavespectrum_params(infolder,i):
    """

    Parameters
    ----------
    infolder
    i

    Returns
    -------
    phi_w,u10,IWA: wind-wave parameters
    Hs_s,phi_s,k_s,sigma_phi,sigma_f: swell parameters
    """
    fn = infolder + 'wavespec_' + f"{i + 1:03d}" + '.npy'
    with open( fn ) as f:
        specprops = f.read().split( ' ' )

    # swell and wind-wave properties
    g=9.81
    phi_w = float( specprops[ 0 ] )
    u10 = float( specprops[ 1 ] )
    IWA = float( specprops[ 2 ] )
    Hs_s = float( specprops[ 3 ] )
    phi_s = float( specprops[ 4 ] )
    k_s= (float( specprops[ 5 ] ) * 2 * np.pi) ** 2 / g
    sigma_phi = float( specprops[ 7 ] )
    sigma_f = float( specprops[ 6 ] )

    return phi_w,u10,IWA,Hs_s,phi_s,k_s,sigma_phi,sigma_f

# some auxiliary information w.r.t. observation geometry
def obs_geo_aux(obs_geo, inc_m, kx, ky):

    # observation geometries
    (obs_geo_concordia, obs_geo_discordia, obs_geo_sentinel1) = (
        obs_geo.concordia,
        obs_geo.discordia,
        obs_geo.sentinel1,
    )

    inc_b_c = obs_geo_concordia.swth_geo.inc2slave_inc( inc_m )
    bist_ang_c = obs_geo_concordia.swth_geo.inc2bistatic_angle_az( inc_m )
    alpha_rot_c = np.arctan2( np.sin( bist_ang_c ) * np.sin( inc_b_c ),
                              (np.sin( inc_m ) + np.cos( bist_ang_c ) * np.sin( inc_b_c )) )

    inc_b_d = obs_geo_discordia.swth_geo.inc2slave_inc( inc_m )
    bist_ang_d = obs_geo_discordia.swth_geo.inc2bistatic_angle_az( inc_m )
    alpha_rot_d = np.arctan2( np.sin( bist_ang_d ) * np.sin( inc_b_d ),
                              (np.sin( inc_m ) + np.cos( bist_ang_d ) * np.sin( inc_b_d )) )

    # we use the griddata interpolator to rotate the spectrum
    # in azimuth this is always the same, so we can use the same indices
    kx_h = kx * np.cos( alpha_rot_c ) - ky * np.sin( alpha_rot_c )
    ky_h = ky * np.cos( alpha_rot_c ) + kx * np.sin( alpha_rot_c )
    xy = np.column_stack( (kx.flatten(), ky.flatten()) )
    uv = np.column_stack( (kx_h.flatten(), ky_h.flatten()) )
    vtx_h, wts_h = griddata_step1( uv, xy )

    kx_t = kx * np.cos( alpha_rot_d ) - ky * np.sin( alpha_rot_d )
    ky_t = ky * np.cos( alpha_rot_d ) + kx * np.sin( alpha_rot_d )
    xy = np.column_stack( (kx.flatten(), ky.flatten()) )
    uv = np.column_stack( (kx_t.flatten(), ky_t.flatten()) )
    vtx_t, wts_t = griddata_step1( uv, xy )

    # some test
    HA_angles = ObsGeoAngles( inc_m, inc_b_c, bist_ang_c )
    HB_angles = ObsGeoAngles( inc_m, inc_b_d, bist_ang_d )
    S1_angles = ObsGeoAngles( inc_m, inc_m, 0 )

    return vtx_h, wts_h, vtx_t, wts_t, HA_angles, HB_angles, S1_angles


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
        xhat[ i ], yhat[ i ], ehat[ i ], varN[ i ], dof[ i ] = wav_inv.estimate_model_parameters( y[ i ], A )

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
        yhat[ i ], ehat[ i ], varN[ i ], dof[ i ] = wav_inv.apply_model( A, xhat[ i ], y[ i ] )

    return yhat, ehat, varN, dof