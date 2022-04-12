__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
from stereoid.oceans.waves.wave_spectra import elfouhaily
from stereoid.oceans.waves.wave_spectra import elfouhaily_spread
from stereoid.oceans.waves.wave_spectra import Kudry_spec
from stereoid.oceans.forward_models import SAR_spectra as SAR_model

def estimate_model_parameters(y,A):
    """
    Parameters
    ----------
    y: model input (example k_s*np.sin(phi_s))
    A: design matrix with spectral parameters (moments, cutoff or a combination)

    Returns
    -------
    xhat: model parameters
    yhat: model fit
    ehat: residuals
    sigma: fit standard deviation
    dof: degrees-of-freedom
    """

    # degrees of freedom
    shp = A.shape
    dof = shp[0] - shp[1]

    # least-squares
    xhat = np.linalg.lstsq( A, y )
    yhat = A.dot( xhat[ 0 ] )
    ehat = y - yhat

    # standard deviation
    sigma=np.sum(ehat**2)

    return xhat, yhat, ehat, sigma, dof

def apply_model(A, xhat, y=np.zeros(2)):
    """
    Parameters
    ----------
    xhat: model parameters
    A: design matrix with spectral parameters (moments, cutoff or a combination)

    Optional input
    ----------
    y: model input (example k_s*np.sin(phi_s))

    ---------------------------------------------------------------
    Returns
    -------
    yhat: model fit

    Optional returns
    ----------
    ehat: residuals
    sigma: fit standard deviation
    dof: degrees-of-freedom
    """

    # degrees of freedom
    shp = A.shape
    dof = shp[0] - shp[1]

    # errors
    yhat = A.dot( xhat )

    if np.mean(y ** 2) != 0:
        ehat = y - yhat

        # standard deviation
        sigma=np.sum(ehat**2)

        return yhat, ehat, sigma, dof

    if np.mean( y ** 2 ) == 0:
        return yhat

def wind_wave_correction( obsgeo, inc_m, kx, ky, kx_ku, ky_ku, u10, phi_w, fetch, n, cross = 1, noise = 1,
                     ord = 5, lambda_c = 0 ):
    """

    Parameters
    ----------
    obsgeo
    inc_m
    kx
    ky
    kx_ku
    ky_ku
    u10
    phi_w
    fetch
    n
    cross
    noise
    ord
    lambda_c

    Returns
    -------
    co_spectra: co_spectra of wind waves only
    cr_spectra: cr_spectra of wind waves only

    """


    if lambda_c != 0:
        print("This option is currently not implemented!")

    # 'long-wave' spectrum for the SAR spectra
    SHP=kx.shape
    dkx = kx[ 0, 1 ] - kx[ 0, 0 ]
    dky = ky[ 1, 0 ] - ky[ 0, 0 ]
    k = np.sqrt(kx**2+ky**2)
    phi_k = np.arctan2(ky,kx)
    dphi = phi_k - phi_w
    dphi = np.angle(np.exp(1j * dphi))
    S = np.where( k > 0, elfouhaily_spread( k, dphi, u10, fetch ) * elfouhaily( k, u10, fetch ) / k, 0 )
    S = S * dkx * dky * SHP[0] * SHP[1] # normalization for the ffts

    # 'short-wave' spectrum for the modulation transfer functions
    k_ku = np.sqrt(kx_ku**2 + ky_ku**2)
    dk_ku = np.gradient( kx_ku[ 0, : ] )
    dks_ku = np.outer( dk_ku, dk_ku )
    B, _, _, _ = Kudry_spec( kx_ku, ky_ku, u10, fetch, phi_w, dks_ku )
    S_ku = np.where( k_ku > 0, B * k_ku ** -4, 0 )


    return SAR_model.run_spectra_SWB( obsgeo, inc_m, S, kx, ky, S_ku, kx_ku, ky_ku, u10, phi_w, n, cross = cross, noise = noise,
                     ord = ord )










'''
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
'''

if __name__ == "__main__":
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from stereoid.oceans.forward_models import SAR_spectra as SAR_model

