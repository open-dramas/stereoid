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
    """Convert a SWAN frequency-direction spectrum to a Cartesian wavenumber spectrum.

    Parameters
    ----------
    E : numpy.ndarray
        SWAN spectrum in m^2/Hz/deg on ``(frequency, direction)``.
    f_s : numpy.ndarray
        Frequency axis in hertz.
    phi_s : numpy.ndarray
        Direction axis in degrees.
    kx, ky : numpy.ndarray
        Target 2-D cross- and along-track wavenumber grids in rad/m.
    dks : numpy.ndarray
        Grid-cell area of the target grid in (rad/m)^2.

    Returns
    -------
    numpy.ndarray
        Wavenumber spectrum on ``kx``, ``ky``, zero outside the SWAN support
        and at ``k = 0``.

    Wavenumbers follow from the deep-water dispersion relation. The spectrum
    is interpolated to the Cartesian grid and rescaled by the Jacobian so that
    the total energy is conserved.
    """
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

    # df
    df = np.reshape( np.gradient( f_s ), [ len( f_s ), 1 ] )
    df = np.outer( df, np.ones( (len( phi_s ), 1) ) )

    # regridding to Cartesian
    E_int = griddata( (kx_s.ravel(), ky_s.ravel()), E.ravel(), (kx.ravel(), ky.ravel()) )
    E_int = np.reshape( E_int, (kx.shape) )

    # rescaling (the wave height, i.e. spectral energy, should be the same)
    k = np.sqrt( kx ** 2 + ky ** 2 )
    I = np.logical_and( E_int == E_int, k != 0 )
    sc = 1 / (2 * k) * np.sqrt( g / k ) * 180 / np.pi / (2 * np.pi)
    S = np.where( I, E_int * sc, 0 )

    return S


# fits a power-law tail on the last resolved bins of each direction and uses it
# to extend the spectrum beyond the model's resolved wavenumber range, instead
# of leaving the hard zero left by griddata's NaN fill outside its convex hull
def _extrapolate_tail( S, k, k_resolved_max, tail_decay=-5.0, k_max_factor=3.0, n_fit=5 ):
    """Extend a polar spectrum beyond its resolved wavenumbers with a power-law tail.

    Parameters
    ----------
    S : numpy.ndarray
        Spectrum with direction on the first axis and wavenumber on the second.
    k : numpy.ndarray
        Wavenumber of each sample, same shape as ``S``.
    k_resolved_max : float
        Largest wavenumber resolved by the input spectrum.
    tail_decay : float, default=-5.0
        Maximum (least steep) log-log slope allowed for the tail.
    k_max_factor : float, default=3.0
        The tail extends up to ``k_max_factor * k_resolved_max``.
    n_fit : int, default=5
        Number of last resolved samples used to fit the slope.

    Returns
    -------
    numpy.ndarray
        Copy of ``S`` with the tail filled in for each direction.
    """
    S = S.copy()
    k_cutoff = k_max_factor * k_resolved_max
    for i in range(S.shape[0]):
        row_k = k[i, :]
        row_S = S[i, :]
        valid = np.logical_and(row_S > 0, row_k <= k_resolved_max)
        idx_valid = np.where(valid)[0]
        if idx_valid.size < 2:
            continue
        idx_fit = idx_valid[-n_fit:]
        slope, _ = np.polyfit(np.log(row_k[idx_fit]), np.log(row_S[idx_fit]), 1)
        slope = min(slope, tail_decay)  # never let a noisy fit grow the tail outward
        k_last = row_k[idx_valid[-1]]
        S_last = row_S[idx_valid[-1]]
        beyond = np.logical_and(row_k > k_last, row_k <= k_cutoff)
        row_S[beyond] = S_last * (row_k[beyond] / k_last) ** slope
        S[i, :] = row_S
    return S


# scales and interpolated a polar SWAN-type spectrum (f,phi) to another polar (k,phi) spectrum
# assumes deep-water conditions
def SWAN2Polar( E, f_s, phi_s, k, phi ):
    """

    Parameters
    ----------
    E: SWAN wave spectrum read with the wavespectra package
    f_s: frequency vector (1D) of SWAN wave spectrum
    phi_s: direction vector (1D) of SWAN wave spectrum (converted from Nautical to Cartesian convention)
    k: wave number vector (1D) for interpolation
    phi: direction vector (1D) for interpolation (radians)

    Returns
    -------
    S: polar spectrum normalized such that Hs=4*sqrt(int int S k dphi dk)
    """

    # to radians
    #dphi = np.absolute( phi_s[ 1 ] - phi_s[ 0 ] )
    phi_s = np.deg2rad( phi_s )

    # we do the interpolation on Cartesian coordinates
    # compute wave numbers for SWAN
    g = 9.81
    omega_s = 2 * np.pi * f_s
    k_s = omega_s ** 2 / g
    kx_s = np.outer( k_s, np.cos( phi_s ) )
    ky_s = np.outer( k_s, np.sin( phi_s ) )

    # compute wave numbers for the interpolation grid
    k, phi = np.meshgrid(k, phi)
    kx = k * np.cos(phi)
    ky = k * np.sin(phi)

    # df
    df = np.reshape( np.gradient( f_s ), [ len( f_s ), 1 ] )
    #df = np.outer( df, np.ones( (len( phi_s ), 1) ) )

    # regridding to Cartesian
    E_int = griddata( (kx_s.ravel(), ky_s.ravel()), E.ravel(), (kx.ravel(), ky.ravel()) )
    E_int = np.reshape( E_int, (k.shape) )

    # rescaling (the wave height, i.e. spectral energy, should be the same)
    # Frechot 2006 Realistic simulation of ocean surface using wave spectra.
    k = np.sqrt( kx ** 2 + ky ** 2 )
    I = np.logical_and( E_int == E_int, k != 0 )
    sc = 1 / (2 * k) * np.sqrt( g / k ) * 180 / np.pi / (2 * np.pi)
    S = np.where( I, E_int * sc, 0 )

    # smoothly extend the tail beyond the model's resolved wavenumber range
    # instead of the hard zero left by griddata's NaN fill, to avoid a
    # discontinuity in the curvature spectrum at the long/short-wave merge
    k_resolved_max = np.max(k_s)
    S = _extrapolate_tail(S, k, k_resolved_max)

    return S


if __name__ == "__main__":
    import matplotlib.pyplot as plt
