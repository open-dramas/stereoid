"""
Author: Marcel Kleinherenbrink
"""

import os
import numpy as np
import scipy as sp
from scipy.interpolate import griddata

# converts a polar SWAN-type spectrum (f,phi) to a Cartesian (kx,ky) spectrum
# assumes deep-water conditions
def SWAN2Cartesian(E,f,phi,kx,ky):
    # E [m^2/Hz/deg]: wave spectrum from SWAN
    # f [Hz]: one-dimensional frequency (as output from SWAN)
    # phi [deg]: one-dimensional direction (as output from SWAN)
    # kx [rad/m]: two-dimensional cross-track wave number
    # ky [rad/m]: two-dimensional along-track wave number

    # to radians
    dphi=phi[1]-phi[0]
    dk=kx[:,1]-kx[:,0]
    phi=np.deg2rad(phi)

    # compute wave numbers
    omega_s=2*np.pi*ws.freq
    k_s=omega_s**2/g
    kx_s=np.outer(k_s,np.cos(phi))
    ky_s=np.outer(k_s,np.sin(phi))

    # wave height
    df=np.reshape(np.gradient(f),[len(f),1])
    df=np.outer(df,np.ones((len(phi),1)))
    # Hs=4*np.sqrt(np.sum(E*df*dphi)) # a bit unnecessary, but doesn't matter

    # regridding
    E_int=griddata((kx_s.ravel(),ky_s.ravel()),E.ravel(),(kx.ravel(),ky.ravel()))
    E_int=np.reshape(E_int,(kx.shape))

    # rescaling (the wave height, i.e. spectral energy, should be the same)
    S=E_int/np.sum(E_int*dk*dk)*np.sum(E*df*dphi)

    return S

if __name__ == "__main__":
    import matplotlib.pyplot as plt