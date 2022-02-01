__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
import netCDF4
from stereoid.oceans.waves.wave_spectra import elfouhaily
from stereoid.oceans.waves.wave_spectra import elfouhaily_spread
import stereoid.oceans.GMF.cmod5n as cmod5n


# FIXME: this does nothing at the moment
def remove_speckle_bias( SAR_spec, kx, ky ):
    # kx,ky: wave numbers (two-dimensional)
    # SAR_spec: 3 x two-dimensional wave spectrum
    SAR_spec = SAR_spec * 1.0

    return 0


# first guess of the wave spectrum
def first_guess_wave_spectrum( SAR_spec, kx, ky, u10, phi_w, IWA, phi_s, k_s, k_w, theta, R, V, mu = 0.5, mtf = 'Schulz' ):
    # kx,ky: wave numbers (two-dimensional)
    # SAR_spec: 3 x two-dimensional wave spectrum
    # u10: wind speed (from the inversion of wind speed/stress)
    # phi_w: wind direction [deg] (from the inversion of wind speed/stress)
    # phi_s: guess of swell direction [deg] (from the imaginary part of the cross-spectrum)
    # k_s: guess of swell wave number (from the peak in the cross-spectrum)
    # k_w: guess of swell wave spectrum width (from the cross-spectrum)
    # IWA: inverse wave age (from the cut-off)
    # theta: master incident angle
    # R: range to target
    # V: platform velocity
    # mu: hydrodynamic relaxation rate (necessary for Schulz RAR mtf)
    # mtf: RAR transfer function

    # wave number and direction
    g = 9.81
    k = np.sqrt( kx ** 2 + ky ** 2 )
    phi = np.arctan2( ky, kx )  # 0 is cross-track direction waves, 90 along-track
    omega = np.sqrt( g * k )  # angular velocity
    theta = np.deg2rad( theta )
    phi_w = np.deg2rad( phi_w )
    phi_s = np.deg2rad( phi_s )

    ############### first guess wind wave spectrum ###############
    # compute fetch from inverse wave age
    X_0 = 22E3
    X = np.arctanh( (IWA / 0.84) ** (-1 / 0.75) ) ** (1 / 0.4) * X_0
    k_0 = g / u10 ** 2
    fetch = X / k_0

    # wave-number spectrum
    Sp = elfouhaily( k, u10, fetch )

    # directional distribution
    dphi = (phi_w - phi + np.pi) % (2 * np.pi) - np.pi  # including unwrapping
    D = elfouhaily_spread( k, dphi, u10, fetch )

    # two dimensional spectrum
    S = Sp * D / k
    S[ 0, 0 ] = 0

    ############### first guess swell spectrum ###############
    # FIXME: we get it from the monostatic one only
    # transfer functions
    # T_x=1/np.tan(theta)
    T_y = -R / V * omega * (kx / k * np.sin( theta ) + 1j * np.cos( theta ))
    T_y[ T_y != T_y ] = 0
    T_I = np.zeros( k.shape )
    if mtf == 'Schulz':
        T_I = -1j * 4 * kx / (np.tan( theta ) * (1 + np.sin( theta ) ** 2)) - 1j * kx / np.tan(
            theta ) + 4.5 * omega * kx ** 2 * (omega - 1j * mu) / (k * (omega ** 2 + mu ** 2))
    if mtf == 'S1':
        dth = 0.001
        sigma = cmod5n.cmod5n_forward( np.array( [ u10, u10 ] ), np.rad2deg( np.array( [ phi_w, phi_w ] ) ),
                                       np.rad2deg( np.array( [ theta, theta + dth ] ) ) )  # use CMOD5n here
        dsigma = (sigma[ 1 ] - sigma[ 0 ]) / dth
        T_I = kx * dsigma / sigma[ 0 ] / np.cos( theta ) * (
                kx / k * np.sin( theta ) + 1j * np.cos( theta ))  # combination of both equations (37)
    T_I[ T_I != T_I ] = 0

    # approximate scaling factor between SAR spectrum and wave spectrum
    T2 = np.absolute( 1j * ky * T_y + T_I ) ** 2 / 2
    SAR_temp = SAR_spec[ :, :, 0 ]
    S_temp = SAR_temp / T2

    # only fit something near the peak
    kx_s = k_s * np.cos( phi_s )
    ky_s = k_s * np.sin( phi_s )
    I = ((kx - kx_s) ** 2 + (ky - ky_s) ** 2) ** 0.5 < k_w
    S[ I ] = S[ I ] + S_temp[ I ]

    return S


if __name__ == "__main__":
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from stereoid.oceans.forward_models import SAR_spectra as SAR_model

    # initial settings
    phi_w = np.deg2rad( 30 )
    u10 = 10
    IWA = 1.2

    # wave numbers in a Cartesian grids (kx=cross,ky=along)
    g = 9.81
    Nk = 256
    lambda_max = 1500  # maximum wavelength (size of image)
    kx = np.ones( (1, Nk) )
    dk = 2 * np.pi / lambda_max  # fundamental frequency
    fs = lambda_max / Nk  # sampling rate
    kx[ 0, 0:int( Nk / 2 ) ] = dk * np.arange( 0, Nk / 2 )
    kx[ 0, int( Nk / 2 ): ] = dk * np.arange( -Nk / 2, 0 )
    kx = np.dot( np.ones( (Nk, 1) ), kx )
    ky = np.transpose( kx )
    lambda_y = 2 * np.pi / ky
    lambda_x = 2 * np.pi / kx
    k = np.sqrt( kx ** 2 + ky ** 2 )
    omega = np.sqrt( g * k )  # angular velocity
    phi = np.arctan2( ky, kx )  # 0 is cross-track direction waves, 90 along-track

    # compute fetch from inverse wave age
    X_0 = 22E3
    X = np.arctanh( (IWA / 0.84) ** (-1 / 0.75) ) ** (1 / 0.4) * X_0
    k_0 = g / u10 ** 2
    fetch = X / k_0
    print( fetch )

    # wave-number spectrum
    Sp = elfouhaily( k, u10, fetch )

    # directional distribution
    dphi = (phi_w - phi + np.pi) % (2 * np.pi) - np.pi  # including unwrapping
    D = elfouhaily_spread( k, dphi, u10, fetch )

    # two dimensional spectrum
    S = Sp * D / k
    S[ 0, 0 ] = 0
    print( np.sqrt( np.sum( S * dk * dk ) ) * 4 )

    # swell spectrum
    phi_s = np.deg2rad( 45 )  # np.deg2rad(15) # wave direction
    f_p = 0.08  # peak frequency
    sigma_f = 0.007  # spread in frequency
    sigma_phi = np.deg2rad( 10 )  # np.deg2rad(5) # spreadk in direction
    Hs = 2  # significant wave height
    k_p = (f_p * 2 * np.pi) ** 2 / g
    lambda_p = (2 * np.pi) / k_p
    print( lambda_p )

    # frequency spectrum
    f = 0.5 / np.pi * np.sqrt( g * k )
    fac_f = 0.25 / np.pi * np.sqrt( g / k )
    amp = (Hs / 4) ** 2 / (sigma_f * np.sqrt( 2 * np.pi ))
    Sp = (amp * np.exp( -(f - f_p) ** 2 / (2 * sigma_f ** 2) ) + 1E-5) * fac_f

    # directional distribution
    dphi = (phi_s - phi + np.pi) % (2 * np.pi) - np.pi  # including unwrapping
    D = np.exp( -dphi ** 2 / (2 * sigma_phi ** 2) ) / (2 * np.pi * sigma_phi ** 2) ** 0.5  # directional component

    # two dimensional spectrum
    S = S + Sp * D / k
    S[ 0, 0 ] = 0

    plt.imshow( np.fft.fftshift( S ), origin = 'lower', cmap = 'Reds', norm = LogNorm( 1, 1000 ) )
    plt.show()
    print( np.sqrt( np.sum( S * dk * dk ) ) * 4 )

    # scaling for input into fft (2*pi-scaling inside of the correlation functions)
    S = S * dk * dk * Nk * Nk

    # forward model of a SAR spectrum
    #rho_II, rho_yy, rho_Iy, rho_yI = SAR_model.corr_func( S, kx, ky, dk, theta = 35 )
    #S_SAR = SAR_model.SAR_spec( rho_II, rho_yy, rho_Iy, rho_yI, kx, ky )
    #S_SAR = np.absolute( S_SAR )  # probably some rounding issues, or problems at (kx,ky==0.5ks)
    #S_SAR[ 0, 0 ] = 0

    #plt.imshow( np.fft.fftshift( S_SAR ), origin = 'lower', cmap = 'Purples', norm = LogNorm( 10, 10000 ) )
    #plt.colorbar()
    #plt.show()

    # make three dimensional matrix and do a first guess
    #print(np.rad2deg( phi_s))
    #SAR_spec = np.dstack( [ S_SAR, S_SAR, S_SAR ] )
    #k_w=0.02 # estimated width of swell spectrum
    #S_first = first_guess_wave_spectrum( SAR_spec, kx, ky, u10, np.rad2deg( phi_w ), IWA, np.rad2deg( phi_s), k_p, k_w, 35, 9E5, 7E3 )

    # first guess
    #plt.imshow( np.fft.fftshift( S_first ), origin = 'lower', cmap = 'Reds', norm = LogNorm( 1, 1000 ) )
    #plt.show()

    # bistatic
    II, yy, xx, Iy, yI, Ix, xI, xy, yx = SAR_model.corr_func_bist( S, kx, ky, theta_t = 35, theta_r = 35, R_t = 850E3,
                                                                   R_r = 850E3, alpha = 0 )
    S_SAR = SAR_model.SAR_spec_bist( II, yy, xx, Iy, yI, Ix, xI, xy, yx, kx, ky )
    S_SAR = np.absolute( S_SAR )  # probably some rounding issues, or problems at (kx,ky==0.5ks)
    S_SAR[ 0, 0 ] = 0

    plt.imshow( np.fft.fftshift( S_SAR ), origin = 'lower', cmap = 'Purples', norm = LogNorm( 10, 10000 ) )
    plt.colorbar()
    plt.show()

    # bistatic
    II, yy, xx, Iy, yI, Ix, xI, xy, yx = SAR_model.corr_func_bist( S, kx, ky, theta_t = 35, theta_r = 39, R_t = 850E3,
                                                                   R_r = 905E3, alpha = -32 )
    S_SAR = SAR_model.SAR_spec_bist( II, yy, xx, Iy, yI, Ix, xI, xy, yx, kx, ky )
    S_SAR = np.absolute( S_SAR )  # probably some rounding issues, or problems at (kx,ky==0.5ks)
    S_SAR[ 0, 0 ] = 0

    plt.imshow( np.fft.fftshift( S_SAR ), origin = 'lower', cmap = 'Purples', norm = LogNorm( 10, 10000 ) )
    plt.colorbar()
    plt.show()

    # bistatic
    II, yy, xx, Iy, yI, Ix, xI, xy, yx = SAR_model.corr_func_bist( S, kx, ky, theta_t = 35, theta_r = 39, R_t = 850E3,
                                                                   R_r = 905E3, alpha = 32 )
    S_SAR = SAR_model.SAR_spec_bist( II, yy, xx, Iy, yI, Ix, xI, xy, yx, kx, ky )
    S_SAR = np.absolute( S_SAR )  # probably some rounding issues, or problems at (kx,ky==0.5ks)
    S_SAR[ 0, 0 ] = 0

    plt.imshow( np.fft.fftshift( S_SAR ), origin = 'lower', cmap = 'Purples', norm = LogNorm( 10, 10000 ) )
    plt.colorbar()
    plt.show()