"""
Author: Marcel Kleinherenbrink
"""

import os
import numpy as np
import scipy as sp
from scipy.interpolate import griddata


# converts a polar SWAN-type spectrum (f,phi) to a Cartesian (kx,ky) spectrum
# assumes deep-water conditions
def SWAN2Cartesian( E, f_s, phi_s, kx, ky, dks ):
    # E [m^2/Hz/deg]: two-dimensional wave spectrum from SWAN (in polar coordinates
    # f [Hz]: one-dimensional frequency (as output from SWAN)
    # phi [deg]: one-dimensional direction (as output from SWAN)
    # kx [rad/m]: two-dimensional cross-track wave number
    # ky [rad/m]: two-dimensional along-track wave number
    # grid cell size [(rad/m)^2]: two-dimensional grid cell size

    # to radians
    dphi = np.absolute( phi_s[ 1 ] - phi_s[ 0 ] )
    phi_s = np.deg2rad( phi_s )

    # compute wave numbers
    g = 9.81
    omega_s = 2 * np.pi * f_s
    k_s = omega_s ** 2 / g
    kx_s = np.outer( k_s, np.cos( phi_s ) )
    ky_s = np.outer( k_s, np.sin( phi_s ) )

    # wave height
    df = np.reshape( np.gradient( f_s ), [ len( f_s ), 1 ] )
    df = np.outer( df, np.ones( (len( phi_s ), 1) ) )
    # Hs=4*np.sqrt(np.sum(E*df*dphi)) # a bit unnecessary, but doesn't matter

    # regridding to Cartesian
    E_int = griddata( (kx_s.ravel(), ky_s.ravel()), E.ravel(), (kx.ravel(), ky.ravel()) )
    E_int = np.reshape( E_int, (kx.shape) )

    # rescaling (the wave height, i.e. spectral energy, should be the same)
    I = (E_int == E_int)
    k = np.sqrt( kx ** 2, ky ** 2 )
    sc = 2 * np.pi / (2 * k) * np.sqrt( g / k )
    S = np.where( I, E_int * sc, 0 )
    # S = np.where(I,E_int / np.sum( E_int[I] * dks[I] ) * np.sum( E * df * dphi ),0)

    return S


if __name__ == "__main__":
    import matplotlib.pyplot as plt
