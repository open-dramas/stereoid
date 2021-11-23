"""
Author: Marcel Kleinherenbrink
"""

import os
import numpy as np
import scipy as sp
# from scipy.stats import f
from scipy import interpolate

# converts a polar SWAN-type spectrum (f,phi) to a Cartesian (kx,ky) spectrum
# assumes deep-water conditions
def SWAN2Cartesian(E,f,phi,kx,ky):
    # E [m^2/Hz/deg]: wave spectrum from SWAN
    # f [Hz]: one-dimensional frequency (as output from SWAN)
    # phi [deg]: one-dimensional direction (as output from SWAN)
    # kx [rad/m]: two-dimensional cross-track wave number
    # ky [rad/m]: two-dimensional along-track wave number



    return S

if __name__ == "__main__":
    import matplotlib.pyplot as plt