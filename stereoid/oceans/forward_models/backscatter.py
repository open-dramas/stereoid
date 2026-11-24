__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
from typing import Optional
from stereoid.oceans.waves.wave_spectra import tuning_param_wb
from stereoid.oceans.waves.wave_spectra import spec_peak
from stereoid.oceans.forward_models.RIM_constants import constants as co
import stereoid.oceans.visualization.wave_spectra_plot as wsplt

# ***** This is the one that is actually used *****
def backscatter_Kudry2023_polar(S, k, phi, k_r, phi_w=0, theta=np.deg2rad(35), u_10=10, S_q: Optional[np.ndarray] = None):
    """Compute Kudryavtsev-2023 monostatic-equivalent NRCS in polar coordinates.

    Parameters
    ----------
    S : numpy.ndarray
        Elevation spectrum used for the backscatter terms.
    k : numpy.ndarray
        Radial wavenumber samples.
    phi : numpy.ndarray
        Wave directions relative to cross-track, in radians.
    k_r : float
        Radar wavenumber corrected for the bistatic geometry.
    phi_w : float, default=0
        Wind direction in radians.
    theta : float, default=35 degrees in radians
        Incidence angle in radians.
    u_10 : float, default=10
        Wind speed in metres per second.
    S_q : numpy.ndarray, optional
        Alternate spectrum used only to calculate the wave-breaking fraction.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, float]
        Specular/Bragg/breaking NRCS components, their incidence-angle
        derivatives, and the wave-breaking fraction.

    The function evaluates the model's specular, Bragg, and breaking-wave
    contributions and estimates the fraction of the surface covered by breakers.
    """

    # gradients and grids
    dk = np.gradient(k)
    dphi = (phi[1] - phi[0]) * np.ones(len(phi))
    k, phi = np.meshgrid(k, phi)
    dk, dphi = np.meshgrid(dk, dphi)

    # wind stress
    u_star = u_10 * np.sqrt((0.8 + 0.065 * u_10) * 1e-3)

    # angular frequency and some conversions
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity

    k_d = co.d * k_r
    k_wb = 2 * np.pi / 0.3  # Kudry et al. 2005, above eq. 19
    k_wb_r = np.min((co.b_r * k_r, k_wb))

    # spectral conversions
    # we have to be careful, single sided B might be required
    B = k ** 4 * S  # saturation spectrum used for the main NRCS terms
    B[0, 0] = 0
    if S_q is None:
        B_q = B
    else:
        B_q = k ** 4 * S_q
        B_q[0, 0] = 0

    # determine k_p
    I_kp = np.argmax(np.sum(S, axis=0))
    k_p = k[0,I_kp]
    k_l = 10*k_p

    ### specular scattering
    # FIXME: not considered for now, do not use this script at low incident angles
    sigma_sp = 0

    #### Bragg scattering
    # set of slopes, incidence angles and a new set of wave numbers for Bragg scattering
    # the probability density function for n
    I = k < k_d
    s_br = np.sqrt(np.sum(np.cos(phi[I]) ** 2 * k[I] ** 3 * S[I] * dk[I] * dphi[I]))
    # print(s_br)
    nk = 400  # hardcoded
    n = np.linspace(-5 * s_br, 5 * s_br, nk, endpoint=True)
    dn = n[1] - n[0]
    P = 1 / (np.sqrt(2 * np.pi) * s_br) * np.exp(-0.5 * n ** 2 / s_br ** 2)

    # incidence angles and a new set of wave numbers for Bragg scattering
    dtheta = 1E-10
    theta_prime = theta - np.arctan(n)
    theta_prime2 = theta - np.arctan(n) + dtheta
    I2 = np.absolute(theta_prime2) < np.pi / 2
    P2 = P[I2]
    I = np.absolute(theta_prime) < np.pi / 2
    P = P[I]  # angles larger than 90 degree cannot exist
    theta_prime = theta_prime[I]
    theta_prime2 = theta_prime2[I2]
    k_b = 2 * k_r * np.sin(theta_prime)  # check this np.absolute()
    k_b2 = 2 * k_r * np.sin(theta_prime2)  # check this np.absolute()
    # print(k_b)

    # reflection coefficients (for each local incidence angle)
    G_VV = scattering_coeff(theta_prime, pol='V')
    G_HH = scattering_coeff(theta_prime, pol='H')

    # recompute the spectrum for the wave numbers k_b # this has to be fixed, it works with a double sided spectrum
    # FIXME: we assume the radar direction is 0, so we can simply interpolate at index 0
    I = np.argmin(np.absolute(phi[:, 0]))
    Ipi = 0
    Sr_temp = 0.5 * S[I, :] + 0.5 * S[Ipi, :]
    Sr_bragg = np.interp(k_b, k[I, :], Sr_temp)
    # Sr_bragg = 10 ** np.interp(np.log10(k_b), np.log10(k[I, :]), np.log10(Sr_temp))
    # k_b_temp=2 * k_r * np.sin(theta)

    # compute bragg scattering for each wave number k_b, eq. 3, Kudry et al. (2005)
    s_bragg_VV = 16 * np.pi * k_r ** 4 * np.absolute(G_VV) ** 2 * Sr_bragg
    s_bragg_HH = 16 * np.pi * k_r ** 4 * np.absolute(G_HH) ** 2 * Sr_bragg

    # Bragg scattering (integrate over certain limits to exclude specular reflections)
    I_lim = 2 * k_r * np.sin(np.absolute(theta_prime)) >= k_d  # eq. 4, Kudry et al. (2005)
    sigma_br_VV = np.sum(s_bragg_VV[I_lim] * P[I_lim] * dn)  # eq. 3, Kudry et al. (2005)
    sigma_br_HH = np.sum(s_bragg_HH[I_lim] * P[I_lim] * dn)  # eq. 3, Kudry et al. (2005)

    # derivative of Bragg scattering
    # FIXME: not fully consistent with the original DopRIM (in Doppler.py), where we use ds_0brdt for the derivative
    Sr2_bragg = np.interp(k_b2, k[I, :], Sr_temp)
    G2_VV = scattering_coeff(theta_prime2, pol='V')
    G2_HH = scattering_coeff(theta_prime2, pol='H')
    s2_bragg_VV = 16 * np.pi * k_r ** 4 * np.absolute(G2_VV) ** 2 * Sr2_bragg
    s2_bragg_HH = 16 * np.pi * k_r ** 4 * np.absolute(G2_HH) ** 2 * Sr2_bragg
    # I_lim = 2 * k_r * np.sin(np.absolute(theta_prime2)) >= k_d  # eq. 4, Kudry et al. (2005)
    dsigmadt_br_VV = 1 / sigma_br_VV * (np.sum(s2_bragg_VV[I_lim] * P2[I_lim] * dn) - sigma_br_VV) / dtheta
    dsigmadt_br_HH = 1 / sigma_br_HH * (np.sum(s2_bragg_HH[I_lim] * P2[I_lim] * dn) - sigma_br_HH) / dtheta
    # print(dsigmadt_br_VV,dsigmadt_br_HH)

    #### wave breaking
    # NRCS and tilting function
    dtheta = 1E-5  # equation 60, Kudry et al. (2003)
    # Note, below eq. 60 they make claims that the below is -3.4 an -8.8 at theta=40,45 deg, this is not exactly correct
    s_0wb = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2
    s_0wb2 = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta + dtheta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2
    ds_0wb = s_0wb2 - s_0wb
    M_wb = 1 / s_0wb * ds_0wb / dtheta

    # distribution of wave breakers
    # k_p = spec_peak( u_10, F )  # spectral peak
    alpha, n, C_b = tuning_param_wb(u_star, C, k)  # Yurovskaya et al. (2013)
    Lambda = k_inv / 2 * (B / alpha) ** (n + 1)
    Lambda_q = k_inv / 2 * (B_q / alpha) ** (n + 1)

    # fraction of wave breakers
    # FIXME: check this, maybe the lowest k should be related to k_p (Lambda is only valid in the equilibrium range)
    I_lims = np.logical_and(k > 0, k < k_wb_r)
    # I_lims = np.logical_and(k > k_l, k < k_wb_r)
    # I_lims = np.logical_and(k > 4*k_p, k < k_wb_r)
    Lambda_int = np.sum(Lambda_q[I_lims] * dphi[I_lims] * dk[I_lims])
    A_wb = np.sum(Lambda_q[I_lims] * dphi[I_lims] * dk[I_lims] * np.cos(-phi[I_lims])) / Lambda_int
    q = co.c_q * Lambda_int  # eq. 27 in Kudry et al. (2005) and eq. 56 in Kudry et al. (2003)

    # wave breaking backscatter
    sigma_wb = s_0wb * (1 + M_wb * co.theta_wb * A_wb)
    # FIXME: not fully consistent with the original DopRIM (in Doppler.py), where we use ds_0wbdt for the derivative
    dsigmadt_wb = 1 / sigma_wb * (s_0wb2 * (1 + M_wb * co.theta_wb * A_wb) - sigma_wb) / dtheta

    # save all NRCS
    # in radar los direction; downwind, upwind, crosswind; derivatives
    sigma_los = np.array([sigma_sp, sigma_br_VV, sigma_br_HH, sigma_wb])
    # sigma_duc=np.array([sigma_wb_do, sigma_wb_up, sigma_wb_cr1, sigma_wb_cr2])
    dsigmadth = np.array([0, dsigmadt_br_VV, dsigmadt_br_HH, dsigmadt_wb])

    # wsplt.plot_wave_breaking(S, k[0,:], phi[:,0], u_10)
    # wsplt.plot_polar_spec(S, k[0,:], phi[:,0], title='merged wave spectrum (wavenumber, trig)', vmax=1, rad_lims=(0,1))
    # wsplt.plot_polar_spec(np.log10(B), k[0,:], phi[:,0], title='merged curvature spectrum (wavenumber, trig)', vmax=-1, rad_lims=(0,1))
    # wsplt.plot_wavenumber_spectra(S, k[0,:], phi[:,0], u10=u_10, k_p=k_p)

    return sigma_los, dsigmadth, q


def backscatter_Kudry2023(S, kx, ky, dks, k_r, phi_w=0, theta=35, u_10=10, degrees: Optional[bool] = True):
    """

    Parameters
    ----------
    S: wave spectrum
    kx: cross-track wave number
    ky: along-track wave number
    dks: two-dimensional spectral resolution
    phi_w: wind direction
    theta: incident angle
    u_10: wind speed
    k_r: wave number corrected for the bistatic geometry
    degrees: boolean

    Returns
    -------

    """

    # to radians
    if degrees:
        theta = np.deg2rad(theta)
        phi_w = np.deg2rad(phi_w)
    u_star = u_10 * np.sqrt((0.8 + 0.065 * u_10) * 1e-3)

    # angular frequency and some conversions
    k = np.sqrt(kx ** 2 + ky ** 2)
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity
    phi_k = np.arctan2(ky, kx)  # wave directions

    k_d = co.d * k_r
    k_wb = 2 * np.pi / 0.3  # Kudry et al. 2005, above eq. 19
    k_wb_r = np.min((co.b_r * k_r, k_wb))

    # spectral conversions
    # we have to be careful, single sided B might be required
    B = k ** 4 * S  # saturation spectrum
    B[0, 0] = 0

    ### specular scattering
    # FIXME: not considered for now, do not use this script at low incident angles
    sigma_sp = 0

    #### Bragg scattering
    # set of slopes, incidence angles and a new set of wave numbers for Bragg scattering
    # the probability density function for n
    s_br = np.sqrt(np.sum(np.cos(phi_k[k < k_d]) ** 2 * k[k < k_d] ** 2 * S[k < k_d] * dks[k < k_d]))
    # print(s_br)
    nk = 400  # hardcoded
    n = np.linspace(-5 * s_br, 5 * s_br, nk, endpoint=True)
    dn = n[1] - n[0]
    P = 1 / (np.sqrt(2 * np.pi) * s_br) * np.exp(-0.5 * n ** 2 / s_br ** 2)

    # incidence angles and a new set of wave numbers for Bragg scattering
    dtheta = 1E-10
    theta_prime = theta - np.arctan(n)
    theta_prime2 = theta - np.arctan(n) + dtheta
    I2 = np.absolute(theta_prime2) < np.pi / 2
    P2 = P[I2]
    I = np.absolute(theta_prime) < np.pi / 2
    P = P[I]  # angles larger than 90 degree cannot exist
    theta_prime = theta_prime[I]
    theta_prime2 = theta_prime2[I2]
    k_b = 2 * k_r * np.sin(theta_prime)  # check this np.absolute()
    k_b2 = 2 * k_r * np.sin(theta_prime2)  # check this np.absolute()

    # reflection coefficients (for each local incidence angle)
    G_VV = scattering_coeff(theta_prime, pol='V')
    G_HH = scattering_coeff(theta_prime, pol='H')

    # recompute the spectrum for the wave numbers k_b # this has to be fixed, it works with a double sided spectrum
    # FIXME: we assume the radar direction is 0, so we can simply interpolate at ky=0
    Sr_temp = 0.5 * S[int((len(ky) - 1) / 2), :] + 0.5 * np.flip(S[int((len(ky) - 1) / 2), :])
    kx_temp = kx[int((len(ky) - 1) / 2), :]
    Sr_bragg = np.interp(k_b, kx_temp[kx_temp > 0], Sr_temp[kx_temp > 0])
    # k_b_temp = 2 * k_r * np.sin(theta)

    # compute bragg scattering for each wave number k_b, eq. 3, Kudry et al. (2005)
    s_bragg_VV = 16 * np.pi * k_r ** 4 * np.absolute(G_VV) ** 2 * Sr_bragg
    s_bragg_HH = 16 * np.pi * k_r ** 4 * np.absolute(G_HH) ** 2 * Sr_bragg

    # Bragg scattering (integrate over certain limits to exclude specular reflections)
    I_lim = 2 * k_r * np.sin(np.absolute(theta_prime)) >= k_d  # eq. 4, Kudry et al. (2005)
    sigma_br_VV = np.sum(s_bragg_VV[I_lim] * P[I_lim] * dn)  # eq. 3, Kudry et al. (2005)
    sigma_br_HH = np.sum(s_bragg_HH[I_lim] * P[I_lim] * dn)  # eq. 3, Kudry et al. (2005)

    # derivative of Bragg scattering
    # FIXME: not fully consistent with the original DopRIM (in Doppler.py), where we use ds_0brdt for the derivative
    Sr2_bragg = np.interp(k_b2, kx_temp[kx_temp > 0], Sr_temp[kx_temp > 0])
    G2_VV = scattering_coeff(theta_prime2, pol='V')
    G2_HH = scattering_coeff(theta_prime2, pol='H')
    s2_bragg_VV = 16 * np.pi * k_r ** 4 * np.absolute(G2_VV) ** 2 * Sr2_bragg
    s2_bragg_HH = 16 * np.pi * k_r ** 4 * np.absolute(G2_HH) ** 2 * Sr2_bragg
    # I_lim = 2 * k_r * np.sin(np.absolute(theta_prime2)) >= k_d  # eq. 4, Kudry et al. (2005)
    dsigmadt_br_VV = 1 / sigma_br_VV * (np.sum(s2_bragg_VV[I_lim] * P2[I_lim] * dn) - sigma_br_VV) / dtheta
    dsigmadt_br_HH = 1 / sigma_br_HH * (np.sum(s2_bragg_HH[I_lim] * P2[I_lim] * dn) - sigma_br_HH) / dtheta
    # print(dsigmadt_br_VV,dsigmadt_br_HH)

    #### wave breaking
    # NRCS and tilting function
    dtheta = 1E-5  # equation 60, Kudry et al. (2003)
    # Note, below eq. 60 they make claims that the below is -3.4 an -8.8 at theta=40,45 deg, this is not exactly correct
    s_0wb = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2
    s_0wb2 = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta + dtheta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2
    ds_0wb = s_0wb2 - s_0wb
    M_wb = 1 / s_0wb * ds_0wb / dtheta

    # distribution of wave breakers
    # k_p = spec_peak( u_10, F )  # spectral peak
    alpha, n, C_b = tuning_param_wb(u_star, C, k)  # Yurovskaya et al. (2013)
    Lambda = k_inv / 2 * (B / alpha) ** (n + 1)

    # fraction of wave breakers
    # FIXME: check this, maybe the lowest k should be related to k_p (Lambda is only valid in the equilibrium range)
    I_lims = np.logical_and(k > 0, k < k_wb_r)
    Lambda_int = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims])
    A_wb = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(-phi_k[I_lims])) / Lambda_int
    q = co.c_q * Lambda_int  # eq. 27 in Kudry et al. (2005) and eq. 56 in Kudry et al. (2003)

    # wave breaking backscatter
    sigma_wb = s_0wb * (1 + M_wb * co.theta_wb * A_wb)
    # FIXME: not fully consistent with the original DopRIM (in Doppler.py), where we use ds_0wbdt for the derivative
    dsigmadt_wb = 1 / sigma_wb * (s_0wb2 * (1 + M_wb * co.theta_wb * A_wb) - sigma_wb) / dtheta

    # downwind, upwind and crosswind wave breaking backscatter
    # FIXME: didn't really carefully check up- and downwind, but shouldn't matter
    # A_wb_up = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(phi_w - phi_k[I_lims])) / Lambda_int
    # A_wb_do = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(phi_w + np.pi - phi_k[I_lims])) / Lambda_int
    # A_wb_cr1 = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(phi_w + np.pi/2 - phi_k[I_lims])) / Lambda_int
    # A_wb_cr2 = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(phi_w - np.pi/2 - phi_k[I_lims])) / Lambda_int
    # sigma_wb_do = s_0wb * (1 + M_wb * co.theta_wb * A_wb_up)
    # sigma_wb_up = s_0wb * (1 + M_wb * co.theta_wb * A_wb_do)
    # sigma_wb_cr1 = s_0wb * (1 + M_wb * co.theta_wb * A_wb_cr1)
    # sigma_wb_cr2 = s_0wb * (1 + M_wb * co.theta_wb * A_wb_cr2)

    # save all NRCS
    # in radar los direction; downwind, upwind, crosswind; derivatives
    sigma_los = np.array([sigma_sp, sigma_br_VV, sigma_br_HH, sigma_wb])
    # sigma_duc=np.array([sigma_wb_do, sigma_wb_up, sigma_wb_cr1, sigma_wb_cr2])
    dsigmadth = np.array([0, dsigmadt_br_VV, dsigmadt_br_HH, dsigmadt_wb])

    return sigma_los, dsigmadth, q


# Kudryavtsev et al. (2005) backscatter
# for a bistatic system, a polarization rotation is required for each scattering mechanism 'backscatter_Kudry2005'
# for bi-static variants, rotate the input spectrum and wind speed by -alpha/2 or alpha/2
def backscatter_Kudry2005(S, kx, ky, dks, 
                          k_r: float =0,
                          phi_w: Optional[float] = 0,
                          theta: Optional[float] = 35,
                          alpha: Optional[float] = 0,
                          pol: Optional[str] = 'V',
                          u_10: Optional[float] = 10,
                          degrees: Optional[bool] = True):
    # S: long-wave two-dimensional spectrum
    # kx,ky: wave numbers
    # dks: two-dimensional wave number resolution of the spectrum
    # theta: incidence angle [deg]
    # pol: transmit polarization
    # u_10: wind speed
    # phi_w: wave direction with respect to the radar [deg]
    # k_r: radar wave length [m]
    # alpha: bistatic angle [deg]

    # to radians
    if degrees:
        theta = np.deg2rad(theta)
        phi_w = np.deg2rad(phi_w)
        alpha = np.deg2rad(alpha)
    u_star = u_10 * np.sqrt((0.8 + 0.065 * u_10) * 1e-3)

    # angular frequency and some conversions
    k = np.sqrt(kx ** 2 + ky ** 2)
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity
    phi_k = np.arctan2(ky, kx)  # wave directions

    # radar wave length
    if k_r == 0:
        la_r = co.c / co.f_c  # radar wave length (this should be picked up from the Harmony cards)
        k_r = 2 * np.pi / la_r  # radar wave number
        # PLD: I moved the next inside the if clause, because we will pass
        # the correcty bistatically scalled k_r to the function instead
        # of computing it (wrongly)
        if alpha != 0:
            k_r = k_r * np.cos(alpha / 2)

    k_d = co.d * k_r
    k_wb = 2 * np.pi / 0.3  # Kudry et al. 2005, above eq. 19
    k_wb_r = np.min((co.b_r * k_r, k_wb))

    # spectral conversions
    # we have to be careful, single sided B might be required
    B = k ** 4 * S  # saturation spectrum
    B[0, 0] = 0

    #### specular reflection
    # large-scale wave mss  # limits for integration not needed if we input S(k < k_d)
    s_i = np.sqrt(
        np.sum(k[k < k_d] ** 2 * np.cos(phi_k[k < k_d]) ** 2 * S[k < k_d] * dks[k < k_d]))
    s_cr = np.sqrt(
        np.sum(k[k < k_d] ** 2 * np.sin(phi_k[k < k_d] - phi_w) ** 2 * S[k < k_d] * dks[k < k_d]))
    s_up = np.sqrt(
        np.sum(k[k < k_d] ** 2 * np.cos(phi_k[k < k_d] - phi_w) ** 2 * S[k < k_d] * dks[k < k_d]))

    # Fresnel coefficients at zero incidence angle (the exponential factor below eq. 5, Kudry2005)
    # FIXME: check if this is not double accounting
    h_s = np.sqrt(np.sum(S[k > k_d] * dks[k > k_d]))
    R = Fresnel_coeff_normal(pol=pol, eps_w=co.eps_w) * np.exp(-4 * k_r ** 2 * h_s ** 2)

    # specular reflection (factor 2 missing in Kudry et al. (2005), compare with Yan Yuan and Kudry et al. (2003)
    s_spec = np.absolute(R) ** 2 / (2 * np.cos(theta) ** 4 * s_up * s_cr) * np.exp(
        -np.tan(theta) ** 2 / (2 * s_i ** 2))

    #### Bragg scattering
    # set of slopes, incidence angles and a new set of wave numbers for Bragg scattering
    # the probability density function for n
    s_br = np.sqrt(np.sum(np.cos(phi_k[k < k_d]) ** 2 * k[k < k_d] ** 2 * S[k < k_d] * dks[k < k_d]))
    nk = 200  # hardcoded
    n = np.linspace(-5 * s_br, 5 * s_br, nk, endpoint=True)
    dn = n[1] - n[0]
    P = 1 / (np.sqrt(2 * np.pi) * s_br) * np.exp(-0.5 * n ** 2 / s_br ** 2)

    # incidence angles and a new set of wave numbers for Bragg scattering
    theta_prime = theta - np.arctan(n)
    P = P[np.absolute(theta_prime) < np.pi / 2]  # angles larger than 90 degree cannot exist
    theta_prime = theta_prime[np.absolute(theta_prime) < np.pi / 2]
    k_b = 2 * k_r * np.sin(theta_prime)  # check this np.absolute()

    # reflection coefficients (for each local incidence angle)
    # FIXME: we ignore the effects of along-track slope on H pol (could be relevant for bistatic?)
    G = scattering_coeff(theta_prime, pol=pol)

    # recompute the spectrum for the wave numbers k_b # this has to be fixed, it works with a double sided spectrum
    # FIXME: we assume the radar direction is 0, so we can simply interpolate at ky=0
    Sr_temp = 0.5 * S[int((len(ky) - 1) / 2), :] + 0.5 * np.flip(S[int((len(ky) - 1) / 2), :])
    kx_temp = kx[int((len(ky) - 1) / 2), :]
    Sr_bragg = np.interp(k_b, kx_temp[kx_temp > 0], Sr_temp[kx_temp > 0])

    # compute bragg scattering for each wave number k_b, eq. 3, Kudry et al. (2005)
    s_bragg = 16 * np.pi * k_r ** 4 * np.absolute(G) ** 2 * Sr_bragg

    # Bragg scattering (integrate over certain limits to exclude specular reflections)
    I_lim = 2 * k_r * np.sin(np.absolute(theta_prime)) >= k_d  # eq. 4, Kudry et al. (2005)
    s_bragg = np.sum(s_bragg[I_lim] * P[I_lim] * dn)  # eq. 3, Kudry et al. (2005)

    #### wave breaking
    # NRCS and tilting function
    dtheta = 1E-5  # equation 60, Kudry et al. (2003)
    # Note, below eq. 60 they make claims that the below is -3.4 an -8.8 at theta=40,45 deg, this is not exactly correct
    s_0wb = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2
    ds_0wb = (1 / np.cos(theta)) ** 4 / co.s_wb ** 2 * np.exp(
        -np.tan(theta + dtheta) ** 2 / co.s_wb ** 2) + co.eps_wb / co.s_wb ** 2 - s_0wb
    M_wb = 1 / s_0wb * ds_0wb / dtheta

    # distribution of wave breakers
    # k_p = spec_peak( u_10, F )  # spectral peak
    alpha, n, C_b = tuning_param_wb(u_star, C, k)  # Yurovskaya et al. (2013)
    Lambda = k_inv / 2 * (B / alpha) ** (n + 1)

    # fraction of wave breakers
    # FIXME: check this, maybe the lowest k should be related to k_p (Lambda is only valid in the equilibrium range)
    I_lims = np.logical_and(k > 0, k < k_wb_r)
    Lambda_int = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims])
    A_wb = np.sum(Lambda[I_lims] * k_inv[I_lims] * dks[I_lims] * np.cos(-phi_k[I_lims])) / Lambda_int
    q = co.c_q * Lambda_int  # eq. 27 in Kudry et al. (2005) and eq. 56 in Kudry et al. (2003)

    # wave breaking backscatter
    s_break = s_0wb * (1 + M_wb * co.theta_wb * A_wb)

    if q > 1:
        print('hi')

    return s_spec, s_bragg, s_break, q  # output: NRCS of specular reflection, Bragg scattering and wave breaking + fraction


# this is based on Kudryavtsev et al. (2019)
def backscatter_crosspol_polar(S, k, phi, k_r, k_p, theta=35, u_10=20, return_dsigmadth=False):
    """Compute cross-polarized Bragg and breaking-wave NRCS components.

    Parameters
    ----------
    S : numpy.ndarray
        Elevation spectrum on the polar grid.
    k : numpy.ndarray
        Radial wavenumber samples.
    phi : numpy.ndarray
        Wave direction samples in radians.
    k_r : float
        Radar wavenumber in radians per metre.
    k_p : float
        Spectral peak wavenumber in radians per metre.
    theta : float
        Incidence angle in radians.
    u_10 : float, default=20
        Wind speed in metres per second.
    return_dsigmadth : bool, default=False
        Also return the tilt MTF of the cross-pol Bragg term.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray] or tuple[numpy.ndarray, numpy.ndarray, float]
        Cross-polarized Bragg and breaking-wave NRCS components and, if
        ``return_dsigmadth``, the tilt MTF ``d ln(sigma_bragg_cross) / d theta``
        of the Bragg term.

    The function applies the Kudryavtsev et al. cross-polarization model to
    the supplied wave spectrum. The tilt MTF is a finite difference in the
    incidence angle, as for the co-pol Bragg MTFs in
    ``backscatter_Kudry2023_polar``.
    """

    # gradients and grids
    #dk = np.gradient(k)
    #dphi = (phi[1] - phi[0]) * np.ones(len(phi))
    k, phi = np.meshgrid(k, phi)
    #dk, dphi = np.meshgrid(dk, dphi)

    # angular frequency and some conversions
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity

    #### Bragg scattering
    # we have to check the 'absolute of Gpp-Gqq', in our function we already take G already absolute
    # FIXME: I use the scattering coefficients from Kudry et al. (2019) here, this gives different results as 2003 or Plant
    Gvv = scattering_coeff_Kudry2019(theta, 'V')
    Ghh = scattering_coeff_Kudry2019(theta, 'H')

    # PC: I take k_p directly from compute_spec
    # spec_peak(u_10, fetch) is done there for LUT mode
    # k_p = spec_peak(u_10, fetch)

    Omega = u_10 * np.sqrt(k_p / co.g)
    # FIXME: check this, in Kudry et al. (2005) double sided in (2019) not?
    I = np.argmin(np.absolute(phi[:, 0]))
    Ipi = 0
    Sr_temp = 0.5 * S[I, :] + 0.5 * S[Ipi, :]

    def bragg_cross(th):
        """Cross-pol Bragg NRCS at incidence th (eq. A1c, Kudry et al. 2019)."""
        k_b = 2 * k_r * np.sin(th)
        k_d = co.d * k_b  # this is for the Kudryavtsev 2019 equation for s_n
        s_n = np.sqrt(0.5 * co.c_sn * np.log(Omega ** -2 * k_d * u_10 ** 2 / co.g))  # take half of A4
        Sr_bragg = np.interp(k_b, k[I, :], Sr_temp)
        B_r = Sr_bragg * k_b ** 4  # saturation spectrum at the Bragg wavenumber
        G_diff = scattering_coeff_Kudry2019(th, 'V') - scattering_coeff_Kudry2019(th, 'H')
        return np.pi * np.tan(th) ** -4 * np.absolute(G_diff) ** 2 * s_n ** 2 / np.sin(th) ** 2 * B_r

    s_bragg = bragg_cross(theta)
    #### wave breaking
    # eq. 11, Kudry et al. (2019)
    s_break = np.pi * np.absolute(Gvv - Ghh) ** 2 / np.tan(theta) ** 4 * co.s_wb ** 2 / (
            2 * np.sin(theta) ** 2) * co.B_wb

    if return_dsigmadth:
        # Tilt MTF of the cross-pol Bragg term, same finite difference as the co-pol Bragg MTFs
        dtheta = 1E-5
        dsigmadt_brcr = (bragg_cross(theta + dtheta) - s_bragg) / dtheta / s_bragg
        return s_bragg, s_break, dsigmadt_brcr

    return s_bragg, s_break



# this is based on Kudryavtsev et al. (2019)
def backscatter_crosspol(S, kx, ky, dks, k_r=0, theta=35, alpha=0, u_10=20, fetch=500E3, degrees=True):
    # S: long-wave two-dimensional spectrum
    # kx,ky: wave numbers
    # dks: two-dimensional wave number resolution of the spectrum
    # theta: incidence angle [deg]
    # pol: transmit polarization
    # u_10: wind speed
    # k_r: radar wave length [m]
    # alpha: bistatic angle [deg]
    # fetch: fetch [m]

    # to radians
    if degrees:
        theta = np.deg2rad(theta)
        alpha = np.deg2rad(alpha)

    # angular frequency and some conversions
    k = np.sqrt(kx ** 2 + ky ** 2)
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity
    phi_k = np.arctan2(ky, kx)  # wave directions

    # radar wave length
    if k_r == 0:
        la_r = co.c / co.f_c  # radar wave length
        k_r = 2 * np.pi / la_r  # radar wave number
        # PLD see comment in previous function. We will pass bistatic-corrected k_r
        if alpha != 0:
            k_r = k_r * np.cos(alpha / 2)

    #### Bragg scattering
    # we have to check the 'absolute of Gpp-Gqq', in our function we already take G already absolute
    k_b = 2 * k_r * np.sin(theta)
    k_d = co.d * k_b  # this is for the Kudryavtsev 2019 equation for s_n
    # FIXME: I use the scattering coefficients from Kudry et al. (2019) here, this gives different results as 2003 or Plant
    Gvv = scattering_coeff_Kudry2019(theta, 'V')
    Ghh = scattering_coeff_Kudry2019(theta, 'H')
    k_p = spec_peak(u_10, fetch)
    Omega = u_10 * np.sqrt(k_p / co.g)
    s_n = np.sqrt(0.5 * co.c_sn * np.log(Omega ** -2 * k_d * u_10 ** 2 / co.g))  # take half of A4
    # print(s_n)
    # print('check')
    # k_d = co.d * k_r # this is for the Kudryavtser 2005 equation for s_n
    # s_n = np.sqrt( np.sum( np.cos( phi_k[ k < k_d ] ) ** 2 * k[ k < k_d ] ** 2 * S[ k < k_d ] * dks[ k < k_d ] ) )
    # print( s_n )
    # FIXME: check this, in Kudry et al. (2005) double sided in (2019) not?
    Sr_temp = 0.5 * S[int((len(ky) - 1) / 2), :] + 0.5 * np.flip(S[int((len(ky) - 1) / 2), :])
    S_r = np.interp(k_b, kx[int((len(ky) - 1) / 2), :], Sr_temp)
    B_r = S_r * k_b ** 4  # saturation spectrum at the Bragg wavenumber
    # eq. A1c, Kudry et al. (2019)
    s_bragg = np.pi * np.tan(theta) ** -4 * np.absolute(Gvv - Ghh) ** 2 * s_n ** 2 / np.sin(theta) ** 2 * B_r
    #### wave breaking
    # eq. 11, Kudry et al. (2019)
    s_break = np.pi * np.absolute(Gvv - Ghh) ** 2 / np.tan(theta) ** 4 * co.s_wb ** 2 / (
            2 * np.sin(theta) ** 2) * co.B_wb

    return s_bragg, s_break


# this is the one of plant (basically Kudry et al. (2019), but multiplied by cos(theta)**2
def scattering_coeff(theta, pol='V', eps_w=73 + 1j * 18):
    """Return the magnitude of the Bragg scattering coefficient.

    Parameters
    ----------
    theta : float or numpy.ndarray
        Local incidence angle in radians.
    pol : str, default='V'
        Polarization, ``'V'`` or ``'H'``.
    eps_w : complex, default=73+18j
        Dielectric constant of sea water.

    Returns
    -------
    float or numpy.ndarray
        ``|G_pp|`` including the ``cos(theta)**2`` factor, following
        Kudryavtsev et al. (2019), eq. A2.
    """
    # theta: incident angle [rad]
    # pol: polarization (H,V)
    if pol == 'V':  # scattering coefficients from Kudry et al. (2019), eq. A2 (cos(theta)**2 missing I think)
        Gpp = np.absolute(
            (eps_w - 1) * (eps_w * (1 + np.sin(theta) ** 2) - np.sin(theta) ** 2) * np.cos(theta) ** 2 / \
            (eps_w * np.cos(theta) + (eps_w - np.sin(theta) ** 2) ** 0.5) ** 2)
    if pol == 'H':
        Gpp = np.absolute(
            (eps_w - 1) * np.cos(theta) ** 2 / (np.cos(theta) + (eps_w - np.sin(theta) ** 2) ** 0.5) ** 2)
    return (Gpp)


# this is the one of  Kudry et al. (2019), which differs from Plant by cos(theta)**2 and we do not take the absolute value
def scattering_coeff_Kudry2019(theta, pol='V', eps_w=73 + 1j * 18):
    """Return the complex Bragg scattering coefficient of Kudryavtsev et al. (2019).

    Parameters
    ----------
    theta : float or numpy.ndarray
        Local incidence angle in radians.
    pol : str, default='V'
        Polarization, ``'V'`` or ``'H'``.
    eps_w : complex, default=73+18j
        Dielectric constant of sea water.

    Returns
    -------
    complex or numpy.ndarray
        Scattering coefficient ``G_pp`` from eq. A2, without the
        ``cos(theta)**2`` factor applied in ``scattering_coeff``.
    """
    # theta: incident angle [rad]
    # pol: polarization (H,V)
    if pol == 'V':  # scattering coefficients from Kudry et al. (2019), eq. A2 (cos(theta)**2 missing I think)
        Gpp = (eps_w - 1) * (eps_w * (1 + np.sin(theta) ** 2) - np.sin(theta) ** 2) / \
              (eps_w * np.cos(theta) + (eps_w - np.sin(theta) ** 2) ** 0.5) ** 2
    if pol == 'H':
        Gpp = (eps_w - 1) / (np.cos(theta) + (eps_w - np.sin(theta) ** 2) ** 0.5) ** 2
    return (Gpp)


def scattering_coeff_Kudry2003(theta, pol='V'):
    # theta: incident angle [rad]
    # pol: polarization (H,V)
    if pol == 'V':  # scattering coefficients from Kudry et al. (2003), eq. 3/4
        Gp0 = np.sqrt(
            np.absolute(np.cos(theta) ** 4 * (1 + np.sin(theta) ** 2) ** 2 / (np.cos(theta) + 0.111) ** 4))
    if pol == 'H':
        Gp0 = np.sqrt(np.absolute(np.cos(theta) ** 4 / (0.111 * np.cos(theta) + 1) ** 4))
    return (Gp0)


def Fresnel_coeff_normal(pol='V', eps_w=73 + 1j * 18):
    # pol: polarization (H,V)
    # eps_w: dielectric constant of water
    if pol == 'H':
        R = np.absolute((np.cos(0) - np.sqrt(eps_w - np.sin(0) ** 2)) / (
                np.cos(0) + np.sqrt(eps_w - np.sin(0) ** 2)))
    if pol == 'V':
        R = np.absolute((np.cos(0) - np.sqrt(eps_w - np.sin(0) ** 2)) / (
                np.cos(0) + np.sqrt(eps_w - np.sin(0) ** 2)))
    return (R)
