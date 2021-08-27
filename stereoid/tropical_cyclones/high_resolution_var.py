__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
from scipy.ndimage import median_filter
from matplotlib import pyplot as plt
from stereoid.tropical_cyclones.constants import constants as co
from stereoid.tropical_cyclones import wave_spectra

# This in an implementation of eq. 44-47 of Kudry et al. (2005) for currents only
# Therefore we only include the first term of eq. 44.
def Kudry2005_currents( B_neq, B_eq, I_swpc, kx, ky, dudx, dvdy, res, u_10, phi_w, fetch, m_star = 1 ):
    # B_neq: non-equilibrium curvature spectrum
    # B_eq: equilibrium curvature spectrum (Kudry2005, Yuroskaya2013, KMC14)
    # I_swpc: rate of short wave energy generation (eq. 19/20, Kudry2005)
    # kx: two-dimensional wave number in the cross-track direction
    # ky: two-dimensional wave number in the along-track direction
    # dudx: two-dimensional divergence in the cross-track direction
    # dvdy: two-dimensional divergence in the along-track direction
    # res: one-dimensional resolution (assumed equal in both directions)
    # u_10: wind speed
    # phi_w [deg]: wind direction
    # fetch: fetch length

    # degrees to radians
    phi_w = np.deg2rad( phi_w )

    # angular velocity and group velocity
    k = np.sqrt( kx ** 2 + ky ** 2 )
    phi = np.arctan2( ky, kx )
    #omega=np.where( k > 0, np.sqrt( co.g * k + co.gamma * k ** 3 / co.rho_w ), 0)
    omega = np.sqrt( co.g * k )
    #C = np.where( k > 0, np.sqrt( co.g / k + co.gamma * k / co.rho_w ), 0 )  # phase speed
    C=np.where( k > 0,omega / k,0)
    Cx=kx/k*C
    Cy=ky/k*C


    # peak phase velocity and group velocity (deep water)
    kp = wave_spectra.spec_peak( u_10, fetch )
    #omegap= np.sqrt( co.g * kp + co.gamma * kp ** 3 / co.rho_w )
    omegap=np.sqrt( co.g * kp )
    cp = omegap / kp
    cg = 1 / 2 * cp
    f = wave_spectra.phi_func( (k / (10 * kp)) ** 2 ) # equivalent as in wave spectrum

    # full (curvature) spectrum
    B = (1 - f) * B_neq + f * B_eq
    B[ k == 0 ] = 0
    S = np.where( k > 0, k ** -4 * B, 0 )

    # some parameters for relaxation time (non-equilibrium and equilibrium)
    # FIXME: this gives a very irratic tau, so we will use the 'estimate' from Kudry2012 for now
    u_star = u_10 * np.sqrt( (0.8 + 0.065 * u_10) * 1e-3 )
    #alpha, n, C_b = wave_spectra.tuning_param_wb( u_star, C, k )
    #C_b[k < kp*10]=0.03
    #beta = C_b * (u_star / C) ** 2 * np.absolute( np.cos( phi - phi_w ) ) * np.cos(
    #    phi - phi_w )  # Kudry2005, eq. 17
    #beta_v = beta - 4 * co.nu * k ** 2 / omega
    #beta_0 = C_b * (u_star / C) ** 2  # Kudry2005, eq. 17

    # relaxation time (non-equilibrium and equilibrium)
    #tau_eq_inv = n * beta_v + (n + 1) * I_swpc / B  # Kudry2005, eq. 34
    #tau_neq_inv = np.maximum( (2 * beta) / m_star, beta_0 )  # Kudry2005, eq. 40
    #tau_neq_inv=(2 * beta) / m_star
    #tau = 1 / ((1-f)*tau_neq_inv + f*tau_eq_inv )
    #tau[k < kp]=1/tau_neq_inv[k < kp]
    # I think the C_b drops below 0 for low k's, with low C_b you get low beta and therefore massive tau
    #tau = median_filter( tau, 5 )
    C_b=0.04
    tau = m_star/(2*C_b)*(u_star/C)**-2 # Kudry et al. (2012) below equation 1


    # get the DFT (watch out, in the paper they use 'Fourier amplitude')
    # since we later take the inverse DFT, this should be fine
    DUDX = np.fft.fft2( dudx )
    DVDY = np.fft.fft2( dvdy )
    #DUDX[ 0, 0 ] = 0
    #DVDY[ 0, 0 ] = 0
    DUDX = np.fft.fftshift( DUDX )
    DVDY = np.fft.fftshift( DVDY )
    SHP = dudx.shape
    Kx = 2 * np.pi / (SHP[ 1 ] * res) * np.arange( -np.floor(SHP[ 1 ] / 2), np.ceil(SHP[ 1 ] / 2), 1 )
    Ky = 2 * np.pi / (SHP[ 0 ] * res) * np.arange( -np.floor(SHP[ 0 ] / 2), np.ceil(SHP[ 0 ] / 2), 1 )
    Kx = np.dot( np.ones( (SHP[ 0 ], 1) ), Kx.reshape( 1, SHP[ 1 ] ) )
    Ky = np.dot( Ky.reshape( SHP[ 0 ], 1 ), np.ones( (1, SHP[ 1 ]) ) )

    # derivative of the wave action spectrum
    k_lim = 0#k[ I ]
    #dlnk = np.gradient( kx[ 0, : ] )/np.absolute(kx[ 0, : ])
    # FIXME: check this, maybe we should use the 'absolute' values for kx here
    dlnk_x = np.gradient( np.log( np.absolute(kx) ), axis = 1 )
    dlnk_y = np.gradient( np.log( np.absolute(ky) ), axis = 0 )
    #dlnk_x[k < 0]=dlnk_x[k < 0]*-1
    #dlnk_y[ k < 0 ] = dlnk_y[ k < 0 ] * -1
    N = np.where( k > k_lim, omega * k ** -1 * S, 0 )
    #dlnN_x = np.gradient( N, axis = 1 )/N # check this, is is different from taking the gradient from the log
    #dlnN_y = np.gradient( N, axis = 0 )/N
    dlnN_x = np.gradient( np.log( N ), axis = 1 )
    dlnN_y = np.gradient( np.log( N ), axis = 0 )
    #mk_x = np.where( k > k_lim, dlnN_x / dlnk, 0 )
    #mk_y = np.where( k > k_lim, (dlnN_y.T / dlnk).T, 0 )
    mk_x = np.where( k > k_lim, dlnN_x / dlnk_x, 0 )
    mk_y = np.where( k > k_lim, dlnN_y / dlnk_y, 0 )
    # FIXME: there appears to be discontinuity in the spectrum, so that mk_x, mk_y have large values
    # dirty trick to solve it
    mk_x = median_filter( mk_x, 5 )
    mk_y = median_filter( mk_y, 5 )

    # this for loop is based on Kudry2005, eq. 43-47
    shp = kx.shape
    B_4D = np.zeros( (shp[ 0 ], shp[ 1 ], SHP[ 0 ], SHP[ 1 ]) )
    # go through all kx,ky
    plt.figure( figsize = (9, 9) )
    for i in range( 0, shp[ 0 ] ):
        for j in range( 0, shp[ 1 ] ):
            if k[ i, j ] > k_lim:
                # we only include the first two terms in Kudry et al. (2005), eq. 46
                # this is then the 'Cartesian version' of the transfer function
                # FIXME: there are four issues here:
                # 1. If the DC of DUDX/DUDY is non-zero, you get something nasty for low wavenumbers
                # 2. In rx/ry cg is used in Kudry2005, which is inconsistent with Kudry2012,
                # if cg is used, the T keeps increasing with descreasing k
                # 3. The T at Kx and -Kx should be conjugates, but at max(|Kx|) and max(|Ky|) the Im should be zero
                rx = tau[ i, j ] * omega[ i, j ] ** -1 * Cx[i,j] * Kx
                ry = tau[ i, j ] * omega[ i, j ] ** -1 * Cy[i,j] * Ky

                # This is a combination of Kudry2005, eq. 44, Kudry2012 eq. 1 and Rascle2014 eq. 2 rewritten
                Tx_comp=tau[i,j]*omega[i,j]**-1/(1+rx**2)*(1-1j*rx)
                Ty_comp=tau[i,j]*omega[i,j]**-1/(1+ry**2)*(1-1j*ry)
                T =  Tx_comp * (mk_x[ i, j ] * DUDX)
                T_sp =  np.fft.ifft2( np.fft.ifftshift( T ) )   # T in spatial domain
                if i == 200 and np.logical_or(np.logical_or(np.logical_or(j == 10000,j==250),j==270),j==290):
                    print(2*np.pi/k[i,j])
                    #plt.plot( Kx[0,:], np.real( T[0,:] )/np.max( np.absolute(np.real(T[0,:])) ),'.', label = str( 2 * np.pi / k[ i, j ] ) )
                    #plt.plot( Kx[ 0, : ], np.imag( T[ 0, : ] ) / np.max( np.absolute(np.imag( T[ 0, : ]) ) ), '.', label = str( 2 * np.pi / k[ i, j ] ) )
                    plt.plot(np.arange(0,len(Kx[0,:])*res,res), np.real( T_sp[0,:] ) ,label=str(2*np.pi/k[i,j]))
                    #plt.colorbar(orientation='horizontal')

                # compute B for kx,ky
                B_4D[ i, j, :, : ] = (1 + T_sp)
    plt.legend()
    plt.show()
    return B_4D


if __name__ == '__main__':
    import os
    import numpy as np
    # import scipy as sp
    from matplotlib import pyplot as plt
    from stereoid.tropical_cyclones.wave_spectra import Kudry_spec
    # from stereoid.tropical_cyclones.high_resolution_var import Kudry2005_currents
    import stereoid.tropical_cyclones.backscatter as backscatter

    g = 9.81
    n_k = 200  # number of frequencies single side (total 2*n_k - 1)
    lambda_min = 0.01  # minimum wave length
    lambda_max = 5000  # maximum wave length
    k_min = 2 * np.pi / lambda_max  # minimum wave number
    k_max = 2 * np.pi / lambda_min  # should at least pass the Bragg wave number
    k = np.reshape( 10 ** np.linspace( np.log10( k_min ), np.log10( k_max ), n_k ), (1, n_k) )
    k = np.append( np.append( -np.flip( k ), 0 ), k )  # double sided spectrum
    omega = np.sqrt( g * np.absolute(k) )
    C = np.where( k != 0, omega / k, 0 )

    # group velocity
    u_10=10
    fetch=100E3
    kp = wave_spectra.spec_peak( u_10, fetch )
    # omegap= np.sqrt( co.g * kp + co.gamma * kp ** 3 / co.rho_w )
    omegap = np.sqrt( co.g * kp )
    cp = omegap / kp
    cg = 1 / 2 * cp

    # relaxation scale
    C_b = 0.04
    m_star=1
    u_star = u_10 * np.sqrt( (0.8 + 0.065 * u_10) * 1e-3 )
    tau = m_star / (2 * C_b) * (u_star / C) ** -2
    l=tau * omega ** -1 * np.absolute(C)
    plt.figure( figsize = (9, 9) )
    plt.plot( k, l, '.' )
    plt.xscale( 'symlog' )
    plt.yscale( 'symlog' )
    plt.show()

    # transfer function
    L=10000
    K= 2*np.pi/L
    print(K)
    r = tau * omega ** -1 * C * K
    T = tau * omega ** -1 / (1 + 1j * r)

    # plot T
    plt.figure(figsize=(9,9))
    plt.plot(k,np.imag(T),'.')
    plt.xscale('symlog')
    plt.show()

    plt.figure( figsize = (9, 9) )
    plt.plot( k, np.absolute( T ), '.' )
    plt.xscale( 'symlog' )
    plt.show()