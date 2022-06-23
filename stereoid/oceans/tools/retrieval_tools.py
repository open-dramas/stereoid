import os
import numpy as np
import xarray as xr
from typing import Optional, Tuple
from stereoid.oceans import RetrievalModel, FwdModelRIM
import stereoid.oceans.tools.read_tools as read_tools
from drama.utils.filtering import smooth1d


def smooth2d(data: np.ndarray, s: int) -> np.ndarray:
    return smooth1d(smooth1d(data, s, axis=0), s, axis=1)


def read_lut(list_lut: dict) -> dict:
    ''' Read Lookup tables '''
    for key in list_lut.keys():
        list_lut[key]['xarray'] = xr.open_dataset(list_lut[key]['file'])
    return list_lut


def read_L1(ifile: str, var: str
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ''' Read L1 data from pickle or dictionnary'''
    if os.path.splitext(ifile)[1] == '.nc':
        dic = read_tools.read_netcdf(ifile, var)
    else:
        dic = read_tools.read_pickle(ifile)
    array = dic[var]
    lon = dic['longitude']
    lat = dic['latitude']
    inc = dic['inc'][:, 0]
    return array, lon, lat, inc


def read_model(ifile: str, var: str
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ''' Read L1 data from pickle or dictionnary'''
    if os.path.splitext(ifile)[1] == '.nc':
        dic = read_tools.read_netcdf(ifile, var)
    else:
        dic = read_tools.read_pickle(ifile)
    array = dic[var]
    lon = dic['longitude']
    lat = dic['latitude']
    return array, lon, lat


def fwd_model_rim(list_lut: dict, obs_geo, dx: float):
    ''' Compute forward model for RIM '''
    nrcs = list_lut['nrcs']['xarray']
    dop = list_lut['dop']['xarray']
    imacs = list_lut['imacs']['xarray']
    cut_off = list_lut['cut_off']['xarray']

    fwdm = FwdModelRIM(nrcs, dop, imacs, cut_off, None, dspd=2,
                       duvec=0.25, model="RIM")

    # # Instantiate retrieval model
    retm = RetrievalModel(fwdm, obs_geo.concordia, obs_geo.discordia,
                          grid_spacing=dx, cartesian=True)

    return fwdm, retm


def retrieve_wind(dic_l1: dict, retm, fetch: float,
                  dir0: Optional[float] = -90, norm0: Optional[float] = None,
                  pol: Optional[str] = 'V', sigma_norm0: Optional[float] = 0.7,
                  sigma_imacs: Optional[float] = 0.04e-3,
                  sigma_dir0: Optional[float] = 20
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ''' Wind stress retrieval '''
    if pol == 'V':
        pol_ind = 1
    else:
        pol_ind = 0
    nrcs = dic_l1['nrcs'][:, :, :, pol_ind]
    imacs = dic_l1['imacs'][:, :, :, pol_ind]

    _res = retm.retrieval_1(nrcs, imacs, fetch, dir0=dir0, sigma_nrcs_db=0.2,
                            sigma_imacs=sigma_imacs, sigma_dir0=sigma_dir0,
                            norm0=norm0, sigma_norm0=sigma_norm0,
                            window="hamming", pol_ind=1)
    w_u, w_v, j1a, j1b, j1d0, dca_fwd = _res
    return w_u, w_v, dca_fwd


def retrieve_tsc(dic_l1: dict, retm, dca_fwd: np.ndarray
                 ) -> Tuple[np.ndarray, np.ndarray]:
    ''' TSC retrieval '''
    # obsgeo.bist_ang.shape
    # mskout = np.sum(wind, axis=-1) < 39
    # dca_fwd = dca_fwd * mskout[:,:, np.newaxis]
    dca_fwd[dca_fwd == 0] = np.nan
    dca = dic_l1['dop'][:, :, :, 1]
    tscv, a, b025 = retm.tscv(dca, dca_fwd, s1_weight=0.25)
    return tscv[:, :, 0], tscv[:, :, 1]
