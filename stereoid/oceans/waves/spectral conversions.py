import os
import numpy as np
import scipy as sp
# from scipy.stats import f
from scipy import interpolate

# converts a polar SWAN-type spectrum (f,phi) to a Cartesian (kx,ky) spectrum
# assumes deep-water conditions
def SWAN2Cartesian(E,f,phi,kx,ky):


    return S