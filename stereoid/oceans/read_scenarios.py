__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

import scipy.io as spio
import numpy as np
from matplotlib import pyplot as plt
from drama import constants as cnst
from drama import utils as drtls
import os


def read_tsc_wind_from_mat(matfile, smp_out=None):
    """
    Read tsc and wind from mat file (in Claudia Pasquero's format)
    :param matfile:
    :return:
    """
    scn = spio.loadmat(matfile)
    tsc_v = np.zeros(scn['usfc'].shape + (2,))
    wind_v = np.zeros_like(tsc_v)
    tsc_v[:, :, 0] = scn['usfc']
    tsc_v[:, :, 1] = scn['vsfc']
    wind_v[:, :, 0] = scn['uwind']
    wind_v[:, :, 1] = scn['vwind']
    lat = scn['lat']
    lon = scn['lon']
    dx = np.radians(lon[0,1] - lon[0,0]) * cnst.r_earth
    dy = np.radians(lat[1, 0] - lat[0, 0]) * cnst.r_earth
    if smp_out is None:
        smp_out = dx
    else:
        # Resample
        nxo = int(np.floor(tsc_v.shape[1] * dx / smp_out))
        nyo = int(np.floor(tsc_v.shape[0] * dy / smp_out))
        xo = np.arange(nxo) * smp_out / dx
        yo = np.arange(nyo) * smp_out / dy
        wind_v = drtls.linresample(drtls.linresample(wind_v, xo, axis=1, extrapolate=True),
                                   yo, axis=0, extrapolate=True)
        tsc_v = drtls.linresample(drtls.linresample(tsc_v, xo, axis=1, extrapolate=True),
                                  yo, axis=0, extrapolate=True)


    return tsc_v, wind_v, smp_out

def read_GoM_scenario(matfile, smp_out=None):
    """
    Read tsc and wind from mat file (in Claudia Pasquero's format)
    :param matfile:
    :return:
    """
    scn = spio.loadmat(matfile)
    excludes = ['__header__', '__version__', '__globals__']
    for key in scn:
        if key not in excludes:
            scn[key] = scn[key].transpose()
    tsc_v = np.zeros(scn['u_s'].shape + (2,))
    wind_v = np.zeros_like(tsc_v)
    tsc_v[:, :, 0] = scn['u_s']
    tsc_v[:, :, 1] = scn['v_s']
    # convert wind stress to wind speed with Cd=1e-3, air_density = 1.22 kg/m^3
    ind = scn['sustr_s'] < 0
    scn['sustr_s'][ind] = -scn['sustr_s'][ind]
    wind_v[:, :, 0] = np.sqrt(scn['sustr_s']/1.22e-3)
    wind_v[:, :, 0][ind] = -wind_v[:, :, 0][ind]
    ind = scn['svstr_s'] < 0
    scn['svstr_s'][ind] = -scn['svstr_s'][ind]
    wind_v[:, :, 1] = np.sqrt(scn['svstr_s']/1.22e-3)
    wind_v[:, :, 1][ind] = -wind_v[:, :, 1][ind]
    zeta = scn['zeta_s']
    lat = scn['lat_s']
    lon = scn['lon_s']
    dx = np.radians(lon[0, 1] - lon[0, 0]) * cnst.r_earth * np.cos(np.radians(lat[0,0]))
    dy = np.radians(lat[1, 0] - lat[0, 0]) * cnst.r_earth
    if smp_out is None:
        smp_out = dx
    else:
        # Resample
        nxo = int(np.floor(tsc_v.shape[1] * dx / smp_out))
        nyo = int(np.floor(tsc_v.shape[0] * dy / smp_out))
        xo = np.arange(nxo) * smp_out / dx
        yo = np.arange(nyo) * smp_out / dy
        wind_v = drtls.linresample(drtls.linresample(wind_v, xo, axis=1, extrapolate=True),
                                   yo, axis=0, extrapolate=True)
        tsc_v = drtls.linresample(drtls.linresample(tsc_v, xo, axis=1, extrapolate=True),
                                  yo, axis=0, extrapolate=True)
        zeta = drtls.linresample(drtls.linresample(zeta, xo, axis=1, extrapolate=True),
                                  yo, axis=0, extrapolate=True)

    return tsc_v, wind_v, zeta, smp_out

if __name__ == '__main__':
    main_dir = "/Users/plopezdekker/Documents/WORK/STEREOID"
    pardir = os.path.join(main_dir, 'PAR')
    datadir = '/Users/plopezdekker/Documents/WORK/STEREOID/DATA/Ocean/Scenarios'
    # scn_file = 'sample_sfc_velocity_wind.mat
    scn_file = 'sample_indian'
    tsc, wind, dx = read_tsc_wind_from_mat(os.path.join(datadir, scn_file), smp_out=1e3)
    # scn = spio.loadmat(os.path.join(datadir, scn_file))
    mtsc = np.linalg.norm(tsc, axis=-1)
    # mtsc = np.sqrt(scn['usfc']**2 + scn['vsfc']**2)
    mwind = np.linalg.norm(wind, axis=-1)
    # mwind = np.sqrt(scn['uwind'] ** 2 + scn['vwind'] ** 2)
    # vorticity
    # rough
    dy = dx
    xs = dx * np.arange(tsc.shape[1])
    ys = dy * np.arange(tsc.shape[0])
    dvtsc_dy, dvtsc_dx = np.gradient(tsc[:, :, 1], dy, dx)
    dutsc_dy, dutsc_dx = np.gradient(tsc[:, :, 0], dy, dx)
    vort_tsc = dvtsc_dx - dutsc_dy
    div_tsc = dutsc_dx + dvtsc_dy

    plt.figure()
    strm_tsc = plt.streamplot(xs / 1e3, ys / 1e3,
                              tsc[:, :, 0], tsc[:, :, 1],
                              color=mtsc, cmap='viridis_r')
    plt.colorbar(strm_tsc.lines)
    plt.figure()

    strm_wind = plt.streamplot(xs / 1e3, ys / 1e3,
                               wind[:, :, 0], wind[:, :, 1],
                               color=mwind, cmap='viridis_r')
    plt.colorbar(strm_wind.lines)

    plt.figure()
    plt.imshow(vort_tsc, origin='lower',
               extent=[xs[0] / 1e3, xs[-1]/1e3, ys[0] / 1e3, ys[-1] / 1e3],
               vmin=-np.max(np.abs(vort_tsc)), vmax=np.max(np.abs(vort_tsc)),
               cmap='bwr')
    plt.title("TSC vorticity")
    plt.colorbar()

    plt.figure()
    plt.imshow(div_tsc, origin='lower',
               extent=[xs[0] / 1e3, xs[-1]/1e3, ys[0] / 1e3, ys[-1] / 1e3],
               vmin=-np.max(np.abs(div_tsc)), vmax=np.max(np.abs(div_tsc)),
               cmap='bwr')
    plt.title("TSC divergence")
    plt.colorbar()
