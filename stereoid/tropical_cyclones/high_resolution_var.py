__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
from stereoid.tropical_cyclones.constants import constants as co


# This in an implementation of eq. 44-47 of Kudry et al. (2005) for currents only
# Therefore we only include the first term of eq. 44.
def Kudry2005_currents( B, kx, ky, dudx, dvdy, res, m_star = 1, C_beta = 0.04 ):
    # B: curvature spectrum (B=k**-4S)
    # kx: two-dimensional wave number in the cross-track direction
    # ky: two-dimensional wave number in the along-track direction
    # dudx: two-dimensional divergence in the cross-track direction
    # dvdy: two-dimensional divergence in the along-track direction
    # res: one-dimensional resolution (assumed equal in both directions)

    # wind-wave-growth constant
    c_tau = m_star / (2 * C_beta)

    # angular velocity
    k = np.sqrt( kx ** 2 + ky ** 2 )
    omega = np.sqrt( co.g * k )
    I = np.argmax( k ** 4 * B )
    cp = omega[ I ] / k[ I ]
    cg = 1 / 2 * cp

    # get the DFT (watch out, in the paper they use 'Fourier amplitude')
    # since we later take the inverse DFT, this should be fine
    DUDX = np.fft.fft2( dudx )
    DVDY = np.fft.fft2( dvdy )
    SHP = dudx.shape
    Kx = 2 * np.pi / (SHP[ 1 ] * res) * np.arange( -SHP[ 1 ] / 2, SHP[ 1 ] / 2, 1 )
    Ky = 2 * np.pi / (SHP[ 0 ] * res) * np.arange( -SHP[ 0 ] / 2, SHP[ 0 ] / 2, 1 )
    Kx = np.dot( np.ones( SHP[ 0 ], 1 ), Kx.reshape( 1, SHP[ 1 ] ) )
    Ky = np.dot( Ky.reshape( SHP[ 0 ], 1 ), np.ones( 1, SHP[ 1 ] ) )
    K = np.sqrt( Kx ** 2 + Ky ** 2 )

    # derivative of the wave action spectrum
    dk = np.gradient(kx[0,:])
    N = np.where( k > 0, omega * k ** -5 * B, 0 )
    mk_y, mk_x = np.gradient(N,dk,dk)

    # go through all kx,ky
    shp = kx.shape
    B_4D = np.zeros( (shp[ 0 ], shp[ 1 ], SHP[ 0 ], SHP[ 1 ]) )
    for i in range( 0, kx ):
        for j in range( 0, ky ):
            # we make the assumption as in Johannessen et al. (2005): divergence is the biggest factor
            # we only include the first two terms in Kudry et al. (2005), eq. 46
            # this is then the 'Cartesian version' of the transfer function
            tau = c_tau * k
            r = tau * omega ** -1 * cg * K
            T = 1 / (1 + r) * omega ** -1 * (mk_x[ i, j ] * DUDX + mk_y[ i, j ] * DVDY)
            T_sp = np.fft.ifft2( T )  # T in spatial domain

            # compute B for kx,ky
            B_4D[ i, j, :, : ] = B[ i, j ] * (1 + T_sp)

    return B_4D


if __name__ == '__main__':
    import os
    import numpy as np
    import SAR_model
    from matplotlib import pyplot as plt
