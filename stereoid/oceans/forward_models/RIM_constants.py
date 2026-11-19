import numpy as np
import scipy.constants

## constants for the Kudry spectrum and RIM model
class constants:
    """Physical and empirical constants for the Kudryavtsev spectrum and RIM model.

    Attributes are class-level constants, for example ``g`` (gravity),
    ``gamma`` (surface tension), ``eps_w`` (dielectric constant of sea water),
    ``c`` (speed of light), ``f_c`` and ``la_r`` (radar carrier frequency and
    wavelength), and the breaking-wave and saturation parameters of
    Kudryavtsev et al. (2003, 2005, 2014, 2019, 2023). Each attribute is
    commented with its source in the class body.
    """
    # some constants
    g = 9.81 # gravitational constant
    gamma = 0.07275  # surface tension
    eps_w = complex(73, 18)  # dielectric constant water
    c = scipy.constants.c # speed-of-light
    f_c = 5.405E9 # carrier frequency (hardcoded)
    la_r = c / f_c  # wavelength C-band radar (hardcoded)
    s_wb = np.sqrt( 0.19 )  # square of the mean square slope of enhanced surface roughness (Kudryavtsev et al, 2003)
    eps_wb = 5E-3  # ratio of vert. to horiz. scale of breaking zone (Kudry et al, 2003)
    theta_wb = 5E-2  # mean tilt of non-Bragg scattering (Kudryavtsev et al, 2003)
    n_g = 5  # power number (Kudryavtsev et al, 2014)
    #alpha_g = 4E-3  # some constant (Kudryavtsev et al, 2005)
    a = 4E-3#5E-3  # saturation level (Kydry et al, 2014)
    rho_w = 1000  # density of sea water
    c_q = 8 # constant for wave breaking (Kudry et al, 2003)
    Kappa = 0.4  # Van Karman constant (Kudry et al, 2003, eq. 19)
    a_star = 0.018  # (Kudry et al, 2003, eq. 21)
    a_v = 0.1  # (Kudry et al, 2003, eq. 21)
    rho_a = 1.225 # air density at sea level
    nu_a = 1.47E-5  # kinematic viscosity air
    d = 1 / 4 # two-scale cut for Bragg (Kudry et al. 2005)
    b_r = 0.1  # minimum wavelength ratio to radar wavenumber
    nu = 1.15E-6  # kinematic viscosity
    c_beta_Y = 1.2E-3 # empirical constant (appendix, Yurovskaya et al., 2013)
    c_b_w_K = 1.2E-2  # empirical constant (below eq. 20, Kudry et al., 2005)
    c_b_w = 2.7E-2 # empirical constant (below eq. A3, Kudry et al., 2014)
    c_b_w_Y = 4.5E-3  # empirical constant (below eq. A4, Kudry et al., 2014)
    # Saturation level of the Bragg-scale roughness inside breaking zones, which sets the
    # cross-pol wave-breaking NRCS (eq. 12, Kudryavtsev et al. 2019). Kudryavtsev et al. (2019)
    # use 1E-2, fitted together with their own breaking fraction q (wind exponent 2.4). With the
    # q of this model, which reproduces their empirical co-pol breaking NRCS (eqs. 6-10), 1E-2
    # leaves the cross-pol breaking NRCS 2.3-4.2 dB below their empirical CP_wb (eqs. 6-10),
    # so B_wb is re-fitted to it here. Residual about +-1 dB, since a constant B_wb cannot
    # reproduce the stronger wind and weaker incidence dependence of CP_wb. 2.2E-2 is about 25x
    # the Bragg saturation of the non-breaking surface, within the "order (or more) of
    # magnitude" Kudryavtsev et al. (2019) require.
    B_wb = 2.2E-2 # re-fitted (was 1E-2, Kudryavtsev et al. 2019)
    m_k = -9/2 # Hansen et al. (2012)
    c_sn=4.5E-3 # cross-pol parameter for Bragg scattering (eq. A4, Kudryavtsev et al. 2019)
    Cm_b = 0.04  # mean value of C_b over transition interval (below A14, Yurovskaya et al. (2013))
    u10_to_driftvel = 0.009  # relation between U10 and effective surface drift velocity, Quilfen '98'
    drift_vel_offset = 0.011  # constant not explicitly mentioned in Quilfen '98'
    c_beta=0.04 # is actually the same as Cm_b, but we use it for Kudryavtsev et al. (2023)
    n_k = -4.5  # nobody knows what this number should be (Kudryavtsev et al. 2023) (I think it is a typo, should be m_k)
