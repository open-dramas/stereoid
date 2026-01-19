import os
import numpy as np
import xarray as xr
import logging
import re
from typing import Optional, Tuple
from scipy.ndimage import gaussian_filter
from scipy.signal import medfilt
from scipy.ndimage import median_filter
from scipy.signal import convolve2d
from scipy.ndimage import map_coordinates as spmp

from drama.utils.filtering import smooth1d
import drama.utils as drtls
import drama.utils.resample as dr_resample

import stereoid.utils.tools as tools
from stereoid.oceans import RetrievalModel, FwdModelRIM
import stereoid.oceans.io.read_tools as read_tools

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
logging.getLogger('numba').setLevel(logging.WARNING)

def smooth2d(data: np.ndarray, s: int) -> np.ndarray:
    return smooth1d(smooth1d(data, s, axis=0), s, axis=1)


def read_lut_xr(par):
    
    lut_directory   = getattr(par,'lut_directory')
    lut_name        = getattr(par,'lut_pattern')
    
    if 'comb' in lut_name:
        lut_path    = os.path.join(lut_directory, lut_name)
        lut         = xr.open_dataset(lut_path)
        return lut
    
    else:
    
        sat = ['S1','HA','HB']
        pol = ['m','M']
        lut = xr.Dataset(coords={'sat': sat,'pol': pol})
    
        for prod in ('nrcs', 'dop', 'imacs', 'cut_off'):
            lut_file    = f'{prod}_{lut_name}'
            lut_path    = os.path.join(lut_directory, lut_file)
            data_in     = xr.open_dataset(lut_path)
            coords      = data_in.coords
            if prod == 'nrcs':
                lut = lut.expand_dims(coords)
        
            if prod == 'imacs':
                _prod = 'macs'
            else:
                _prod = prod

            shape = [lut.sizes[c] for c in coords]
            shape.append(3) # sat
            shape.append(2) # pol
            if _prod == 'macs':
                lut = lut.assign({_prod: (('incidence','wind_direction','wind_norm','wave_age','sat','pol'), 
                    np.nan*np.ones(shape)+1j*np.nan*np.ones(shape))})
            else:
                lut = lut.assign({_prod: (('incidence','wind_direction','wind_norm','wave_age','sat','pol'), 
                    np.nan*np.ones(shape))})
        
            for _sat in sat:
                for _pol in pol:
                    if _sat == 'S1' and _pol == 'm':
                        key = _prod + '_' + _sat + '_H'
                    elif _sat == 'S1' and _pol == 'M':
                        key = _prod + '_' + _sat + '_V'
                    else:
                        key = _prod + '_' + _sat + '_' + _pol
                
                    if prod == 'imacs':
                        lut[_prod].loc[dict(sat=_sat,pol=_pol)] = data_in[f'real_{key}'] + 1j*data_in[f'imag_{key}']
                    else:
                        lut[_prod].loc[dict(sat=_sat,pol=_pol)] = data_in[key]
                    
        lut = lut.rename({'wave_age': 'iwa'})
        
        return lut

def read_lut(list_lut: dict) -> dict:
    ''' Read Lookup tables '''
    for key in list_lut.keys():
        list_lut[key]['xarray'] = xr.open_dataset(list_lut[key]['file'])

    x=list_lut['nrcs']['xarray']
    diwa=float(x.wave_age[1]-x.wave_age[0])
    dwn=float(x.wind_norm[1]-x.wind_norm[0])
    dwd=float(x.wind_direction[1]-x.wind_direction[0])
    return list_lut

def read_L1_xr(l1_dir: str, par):
    ''' Read L1 data from pickle or dictionnary'''
    
    filt_dop    = None #getattr(par,'filt_dop')
    filt_cutoff = getattr(par,'filt_cutoff')
    filt_macs   = getattr(par,'filt_macs')
    
    # -- Read dirs
    l1b_dir     = os.path.join(l1_dir,'L1b')
    l1c_dir     = os.path.join(l1_dir,'L1c')
    contents    = os.listdir(l1b_dir)

    # -- NRCS
    idx         = int(np.where(np.array([s.find('NRCS') for s in contents]) == 0)[0])
    nrcs_file   = contents[idx]
    l1          = xr.open_dataset(os.path.join(l1b_dir,nrcs_file))
    shape_l1b   = [l1.sizes['az'],l1.sizes['grg']]

    # -- Doppler
    idx         = int(np.where(np.array([s.find('GDC') for s in contents]) == 0)[0])
    dop_file    = contents[idx]
    
    if filt_dop is None:
        l1          = xr.merge([l1,xr.open_dataset(os.path.join(l1b_dir,dop_file))],compat='override',combine_attrs='override')
    else:
        l1          = l1.assign({"dop": (("az","grg","sat","pol"), np.nan*np.ones_like(l1['nrcs'].values) )})
        dop_data    = xr.open_dataset(os.path.join(l1b_dir,dop_file))
    
        # Filter Doppler    
        for sat in dop_data['sat']:
            for pol in dop_data['pol']:
                dop = dop_data['dop'].sel(dict(sat=sat,pol=pol)).values
                dop = gaussian_filter(dop,(filt_dop, filt_dop))
                l1['dop'].loc[dict(sat=sat,pol=pol)] = dop
    
    # -- Cutoff
    contents    = os.listdir(l1c_dir)
    idx         = int(np.where(np.array([s.find('cut_off') for s in contents]) == 0)[0])
    cutoff_file = contents[idx]
    cutoff_data = xr.open_dataset(os.path.join(l1c_dir,cutoff_file))       
    l1          = l1.assign({"cut_off": (("az","grg","sat","pol"), np.nan*np.ones_like(l1['nrcs'].values) )})

    # Filter and resample cutoff
    for sat in cutoff_data['sat']:
        for pol in cutoff_data['pol']:
            cutoff = cutoff_data['cut_off'].sel(dict(sat=sat,pol=pol)).values
            if getattr(par,'filter_l1c'):
                cutoff = median_filter(cutoff,(filt_cutoff, filt_cutoff))
            
            l1['cut_off'].loc[dict(sat=sat,pol=pol)] = dr_resample.lincongrid2d(cutoff, shape_l1b)
            
            # this removes the iwa dependence, so that cut_off is not used in the minimization
            if getattr(par,'no_iwa') == 1:
                l1['cut_off'].loc[dict(sat=sat,pol=pol)]=0
                print('Warning! No iwa considered. Only for retrieval type 2.')
    
    # -- MACS
    idx         = int(np.where(np.array([s.find('MACS') for s in contents]) == 0)[0])
    imacs_file  = contents[idx]
    macs_data   = xr.open_dataset(os.path.join(l1c_dir,imacs_file))
    l1          = l1.assign({"rmacs": (("az","grg","sat","pol"), np.nan*np.ones_like(l1['nrcs'].values))})
    l1          = l1.assign({"imacs": (("az","grg","sat","pol"), np.nan*np.ones_like(l1['nrcs'].values))})

    # Filter and resample MACS
    for sat in macs_data['sat']:
        for pol in macs_data['pol']:

            if 'macs' in macs_data.data_vars:
                macs_data = macs_data.assign({'rmacs': (('az','grg','sat','pol'), macs_data.macs.values['r'])})
                macs_data = macs_data.assign({'imacs': (('az','grg','sat','pol'), macs_data.macs.values['i'])})

            rmacs = macs_data['rmacs'].sel(dict(sat=sat,pol=pol)).values
            imacs = macs_data['imacs'].sel(dict(sat=sat,pol=pol)).values
            
            # Think this is allowed because real and imag components are orthogonal
            if getattr(par,'filter_l1c'):
                rmacs = median_filter(rmacs,(filt_macs, filt_macs))
                imacs = median_filter(imacs,(filt_macs, filt_macs))
            
            rmacs_resamp = dr_resample.lincongrid2d(rmacs, shape_l1b)
            imacs_resamp = dr_resample.lincongrid2d(imacs, shape_l1b)
            
            l1['rmacs'].loc[dict(sat=sat,pol=pol)] = rmacs_resamp
            l1['imacs'].loc[dict(sat=sat,pol=pol)] = imacs_resamp

    # Make sure everything is sorted correctly
    l1      = tools.sort_dataset(l1)
    order   = ['az','grg','sat','pol']
    l1      = l1.transpose(*order)

    return l1

def lut_pol2cart(lut_pol, par, order=3):

        u_max   = lut_pol.wind_norm.max().values
        du      = getattr(par,'duvec')
        nu      = int(2 * np.ceil(u_max / du))
        w_u     = np.linspace(-u_max, u_max, nu)
        w_v     = np.linspace(-u_max, u_max, nu)
        
        # "x" and "y" are numpy arrays with the desired cartesian coordinates
        # we make a meshgrid with them
        ug, vg = np.meshgrid(w_u, w_v)

        # Now that we have the ug and vg coordinates of each point in the output plane
        # we can calculate their corresponding theta and range
        wdir = np.degrees(np.arctan2(vg, ug)).ravel()
        wspd = (np.sqrt(vg ** 2 + ug ** 2)).ravel()
        
        wdir_step = 10
        wspd_step = getattr(par,'dspd')
        wspd_min  = 4
        
        # Negative angles are corrected
        wdir[wdir < 0] = 360 + wdir[wdir < 0]
        
        # REVIEW: I dont understand this at all
        coords_wdir = wdir / wdir_step + 2
        coords_wspd = (wspd - wspd_min) / wspd_step
        coords      = np.vstack((coords_wdir, coords_wspd))

        # Initialize cartesian outputs
        shpin       = lut_pol.nrcs.shape
        shpout      = (lut_pol.sat.shape[0], lut_pol.pol.shape[0], lut_pol.iwa.shape[0], lut_pol.incidence.shape[0], nu, nu)
        lut_crt     = xr.Dataset(
                        data_vars=dict(
                            nrcs        = (('sat', 'pol', 'iwa', 'incidence', 'w_v', 'w_u'), np.zeros(shpout)),
                            dop         = (('sat', 'pol', 'iwa', 'incidence', 'w_v', 'w_u'), np.zeros(shpout)),
                            cut_off     = (('sat', 'pol', 'iwa', 'incidence', 'w_v', 'w_u'), np.zeros(shpout)),
                            rmacs       = (('sat', 'pol', 'iwa', 'incidence', 'w_v', 'w_u'), np.zeros(shpout)),
                            imacs       = (('sat', 'pol', 'iwa', 'incidence', 'w_v', 'w_u'), np.zeros(shpout)),
                        ),
                        coords=dict(
                            sat         = lut_pol.sat.values,
                            pol         = lut_pol.pol.values,
                            iwa         = lut_pol.iwa.values,
                            incidence   = lut_pol.incidence.values,
                            w_v         = w_v,
                            w_u         = w_u
                        )
                    )
        
        # Loop over all variables, interpolate and convert to cartesian
        for sat in lut_crt.sat:
            for pol in lut_crt.pol:
                for iwa in lut_crt.iwa:
                    for inc in lut_crt.incidence:
                        
                        # NRCS
                        # To avoid holes in the 360º - 0º boundary, the last few angles copied in the begining
                        polar_nrcs = np.vstack((
                            lut_pol.nrcs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            lut_pol.nrcs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            lut_pol.nrcs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_nrcs,coords,order=order,mode="constant",cval=np.nan)
                        lut_crt.nrcs.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))

                        # Doppler
                        polar_dop = np.vstack((
                            lut_pol.dop.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            lut_pol.dop.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            lut_pol.dop.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_dop,coords,order=order,mode="constant",cval=np.nan)
                        lut_crt.dop.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))

                        # MACS
                        # Keep components separate because netcdf cant handle complex numbers
                        polar_rmacs = np.vstack((
                            np.real(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy()),
                            np.real(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy()),
                            np.real(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy())
                        ))
                        polar_imacs = np.vstack((
                            np.imag(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy()),
                            np.imag(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy()),
                            np.imag(lut_pol.macs.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy())
                        ))
                        rtmp = spmp(polar_rmacs,coords,order=order,mode="constant",cval=np.nan)
                        itmp = spmp(polar_imacs,coords,order=order,mode="constant",cval=np.nan)
                        lut_crt.rmacs.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = rtmp.reshape((nu, nu))
                        lut_crt.imacs.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = itmp.reshape((nu, nu))

                        # Cut-off
                        polar_cutoff = np.vstack((
                            lut_pol.cut_off.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            lut_pol.cut_off.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            lut_pol.cut_off.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_cutoff,coords,order=order,mode="constant",cval=np.nan)
                        lut_crt.cut_off.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))
                        
        # Incidence angle interpolation
        inc_max             = lut_crt.incidence.max().values
        inc_min             = lut_crt.incidence.min().values
        ninc                = int(np.ceil((inc_max - inc_min) / getattr(par,'dinc')))
        inc_interp          = np.linspace(inc_min, inc_max, ninc + 1)
        lut_crt['nrcs']     = lut_crt.nrcs.interp(incidence=inc_interp)
        lut_crt['dop']      = lut_crt.dop.interp(incidence=inc_interp)
        lut_crt['rmacs']    = lut_crt.rmacs.interp(incidence=inc_interp)
        lut_crt['imacs']    = lut_crt.imacs.interp(incidence=inc_interp)
        lut_crt['cut_off']  = lut_crt.cut_off.interp(incidence=inc_interp)
        
        return lut_crt

def read_L1(ifile: str, var: str, normalise_imacs: bool = False
            ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ''' Read L1 data from pickle or dictionnary'''
    if os.path.splitext(ifile)[1] == '.nc':
        list_var = [var, 'longitude', 'latitude', 'inc']
        dic = read_tools.read_netcdf(ifile, list_var=list_var)
    else:
        dic = read_tools.read_pickle(ifile)
    array = dic[var]
    lon = dic['longitude']
    lat = dic['latitude']
    inc = dic['inc'][:, 0]
    if var == 'imacs':
        if normalise_imacs == True:
            list_var = ['rmacs', 'longitude', 'latitude', 'inc']
            dic = read_tools.read_netcdf(ifile, list_var=list_var)
            array=array/dic['rmacs']

    return array, lon, lat, inc


def read_model(ifile: str, var: str
               ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ''' Read L1 data from pickle or dictionnary'''
    if os.path.splitext(ifile)[1] == '.nc':
        list_var = [var, 'longitude', 'latitude']
        dic = read_tools.read_netcdf(ifile, list_var=list_var)
    else:
        dic = read_tools.read_pickle(ifile)
    array = dic[var]
    lon = dic['longitude']
    lat = dic['latitude']
    return array, lon, lat


def fwd_model_rim(lut, obs_geo, par):
    ''' Compute forward model for RIM '''
    # nrcs            = lut['nrcs']['xarray']
    # dop             = lut['dop']['xarray']
    # imacs           = lut['imacs']['xarray']
    # cut_off         = lut['cut_off']['xarray']

    nrcs        = lut['nrcs']
    dop         = lut['dop']
    cut_off     = lut['cut_off']
    
    if getattr(par,'normalise_imacs'):
        imacs   = np.imag(lut['macs'])/np.real(lut['macs']) # Use MACS ratio
    else:
        imacs   = np.imag(lut['macs'])

    # LUT interpolation deltas
    dspd            = getattr(par,'dspd')
    duvec           = getattr(par,'duvec')
    dx              = getattr(par,'dx')
    daz             = getattr(par,'daz')
    dinc            = getattr(par,'dinc')

    fwdm = FwdModelRIM(nrcs, 
                       dop, 
                       imacs, 
                       cut_off, 
                       daz=daz,
                       dinc=dinc,
                       dspd=dspd,
                       duvec=duvec,
                       model="RIM")

    # # Instantiate retrieval model
    retm = RetrievalModel(fwdm, 
                          obs_geo.concordia, 
                          obs_geo.discordia,
                          grid_spacing=dx, 
                          cartesian=True,
                          f0=getattr(par,'f0'))

    return fwdm, retm


def mask_invalid_retrieval(w_u: np.ndarray, 
                           w_v: np.ndarray, 
                           j1a: np.ndarray,
                           j1b: np.ndarray,
                           j1d0: np.ndarray, 
                           threshold_j: float,
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Mask invalid values when values retrieved are outside the range of the
    LUTs"""
    
    j1min = j1a + j1b + j1d0
        
    w_u[np.where(j1min > threshold_j)] = np.nan
    w_v[np.where(j1min > threshold_j)] = np.nan
    
    return w_u, w_v


def mask_invalid_nrcs(w_u: np.ndarray, 
                      w_v: np.ndarray, 
                      nrcs: np.ndarray,
                      filter_factor: int, 
                      threshold_nrcs: float
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ Mask values where nrcs for S1 is outside the valid range """
    if (filter_factor % 2) == 0:
        filter_factor += 1
    for ind in range(3):
        nrcs_db = drtls.db(nrcs[:, :, ind])
        lr_nrcs_db = medfilt(nrcs_db, filter_factor)
        hr_nrcs_db = nrcs_db - lr_nrcs_db

        w_u[np.where(hr_nrcs_db > threshold_nrcs)] = np.nan
        w_v[np.where(hr_nrcs_db > threshold_nrcs)] = np.nan
    return w_u, w_v


def filter_nrcs_dualpol(nrcs: np.ndarray,
                nrcs_std: np.ndarray,
                dop: np.ndarray, 
                wnd_dir: np.ndarray, 
                wnd_norm: np.ndarray,
                imacs: np.ndarray, 
                cut_off: np.ndarray, 
                incm: np.ndarray, 
                rfac: int
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    shp_nrcs    = (np.round(nrcs.shape[0] / rfac), np.round(nrcs.shape[1] / rfac))
    shape       = (int(shp_nrcs[0]), int(shp_nrcs[1]), nrcs.shape[2], 2) # az, grg, sat, pol
    lr_nrcs     = np.full(shape, np.nan)
    lr_nrcs_std = np.full(shape, np.nan)
    lr_dop      = np.full(shape, np.nan)
    lr_imacs    = np.full(shape, np.nan)  
    lr_cut_off  = np.full(shape, np.nan)

    for ind in range(3):
        
        tmp = gaussian_filter(nrcs[:, :, ind], sigma=(rfac / 2))
        lr_nrcs[:, :, ind, :] = tmp[::rfac, ::rfac]
        
        tmp = gaussian_filter(nrcs_std[:, :, ind], sigma=(rfac / 2))
        lr_nrcs_std[:, :, ind, :] = tmp[::rfac, ::rfac]
        
        tmp = gaussian_filter(dop[:, :, ind], sigma=(rfac / 2))
        lr_dop[:, :, ind, :] = tmp[::rfac, ::rfac]

        tmp = gaussian_filter(imacs[:, :, ind], sigma=(rfac / 2))
        lr_imacs[:, :, ind, :] = + tmp[::rfac, ::rfac]

        tmp = gaussian_filter(cut_off[:, :, ind], sigma=(rfac / 2))
        lr_cut_off[:, :, ind, :] = + tmp[::rfac, ::rfac]

    tmp = gaussian_filter(wnd_dir[:, :], sigma=(rfac / 2))
    lr_wnd_dir = + tmp[::rfac, ::rfac]
    
    tmp = gaussian_filter(wnd_norm[:, :], sigma=(rfac / 2))
    lr_wnd_norm = + tmp[::rfac, ::rfac]
    
    lr_incm = + incm[::rfac]
    
    return lr_nrcs, lr_nrcs_std, lr_dop, lr_wnd_dir, lr_wnd_norm, lr_imacs, lr_incm, lr_cut_off

def filter_nrcs(nrcs: np.ndarray, 
                wnd_dir: np.ndarray, 
                wnd_norm: np.ndarray,
                imacs: np.ndarray, 
                cut_off: np.ndarray, 
                incm: np.ndarray, 
                rfac: int
                ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    
    shp_nrcs    = (np.round(nrcs.shape[0] / rfac), np.round(nrcs.shape[1] / rfac))
    shape       = (int(shp_nrcs[0]), int(shp_nrcs[1]), nrcs.shape[2])
    lr_nrcs     = np.full(shape, np.nan)
    lr_imacs    = np.full(shape, np.nan)
    lr_cut_off  = np.full(shape, np.nan)

    for ind in range(3):
        
        tmp = gaussian_filter(nrcs[:, :, ind], sigma=(rfac / 2))
        lr_nrcs[:, :, ind] = tmp[::rfac, ::rfac]

        tmp = gaussian_filter(imacs[:, :, ind], sigma=(rfac / 2))
        lr_imacs[:, :, ind] = + tmp[::rfac, ::rfac]

        tmp = gaussian_filter(cut_off[:, :, ind], sigma=(rfac / 2))
        lr_cut_off[:, :, ind] = + tmp[::rfac, ::rfac]

    tmp = gaussian_filter(wnd_dir[:, :], sigma=(rfac / 2))
    lr_wnd_dir = + tmp[::rfac, ::rfac]
    
    tmp = gaussian_filter(wnd_norm[:, :], sigma=(rfac / 2))
    lr_wnd_norm = + tmp[::rfac, ::rfac]
    
    lr_incm = + incm[::rfac]
    
    return lr_nrcs, lr_wnd_dir, lr_wnd_norm, lr_imacs, lr_incm, lr_cut_off


def retrieve_wind(par,
                  l1,
                  retm, 
                  fetch: float,
                  dir0,
                  norm0,
                  sigma_norm0: list = [1.7, 0.8],
                  sigma_imacs: list = [8e-6, 8e-6], #[0.03e-4, 0.08e-4],
                  sigma_dir0: list = [1, 10],
                  sigma_dca: float = 5,
                  rfac: list = [10, 1],
                  threshold_j: Optional[float] = 40,
                  threshold_nrcs: Optional[float] = 1,
                  filter_nrcs_length: Optional[int] = 5,
                  weight_imacs: list = [[0.5, 1., 1.], [1., 1., 1.]],
                  weight_nrcs: list = [[0.5, 1., 1.], [1., 1., 1.]],
                  retrieval_type: Optional[str] = 'two_step',
                  mask_invalid: Optional[bool] = True,
                  pol: str = 'M',
                  dual_pol: bool = False
                  ):
    
    ''' Wind stress retrieval '''
    
    # Make sure everything is sorted correctly
    l1          = tools.sort_dataset(l1)
    order       = ['az','grg','sat','pol']
    l1          = l1.transpose(*order)

    # nrcs        = l1['nrcs'].values
    # nrcs_std    = l1['std_nrcs'].values
    # dop         = l1['dop'].values
    # dop_std     = l1['std_dop'].values
    # cut_off     = l1['cut_off'].values
    nrcs        = l1['nrcs'].sel(pol='M').values
    # nrcs_std    = l1['std_nrcs'].sel(pol='M').values
    # dop         = l1['dop'].sel(pol='M').values
    # dop_std     = l1['std_dop'].sel(pol='M').values
    cut_off     = l1['cut_off'].sel(pol='M').values
    
    if getattr(par,'normalise_imacs'):
        imacs = l1['imacs'].sel(pol='M').values/l1['rmacs'].sel(pol='M').values
    else:
        imacs = l1['imacs'].sel(pol='M').values
    
    if dir0 is not None:
        dir0        = np.degrees(dir0)
        wnd_dir     = dir0.copy()
    else:
        wnd_dir     = np.zeros_like(l1['nrcs'].sel(sat='S1',pol=pol).values)
        
    if norm0 is not None:
        wnd_norm    = norm0.copy()
    else:
        wnd_norm    = np.zeros_like(l1['nrcs'].sel(sat='S1',pol=pol).values)
        

    # pyramidal processing, the index goes through the pyramidal levels
    for ind in range(len(rfac)):

        # filtering applied for the pyramid levels
        print(f'process level {ind} of pyramid with {rfac[ind]} filtering')
        logger.info(f'process level {ind} of pyramid with {rfac[ind]} filtering')
        
        if rfac[ind] != 1:
            # _res = filter_nrcs(nrcs, nrcs_std, dop, wnd_dir, wnd_norm, imacs, cut_off, retm.incm_ind, rfac[ind])
            # lr_nrcs, lr_nrcs_std, lr_dop, lr_wnd_dir, lr_wnd_norm, lr_imacs, retm.incm_ind_lr, lr_cut_off = _res
            _res = filter_nrcs(nrcs, wnd_dir, wnd_norm, imacs, cut_off, retm.incm_ind, rfac[ind])
            lr_nrcs, lr_wnd_dir, lr_wnd_norm, lr_imacs, retm.incm_ind_lr, lr_cut_off = _res
        
            if dir0 is None:
                lr_wnd_dir = None
            if norm0 is None:
                lr_wnd_norm = None
        
        else:
            lr_nrcs = nrcs.copy()
            # lr_nrcs_std = nrcs_std.copy()
            # lr_dop = dop.copy()
            lr_wnd_dir = wnd_dir.copy()
            lr_wnd_norm = wnd_norm.copy()
            lr_imacs = imacs.copy()
            lr_cut_off = cut_off.copy()
            retm.incm_ind_lr = retm.incm_ind.copy()

        # _res = retm.retrieval_2(
        #     lr_nrcs,
        #     lr_dop, 
        #     lr_imacs, 
        #     lr_cut_off, 
        #     dir0=lr_wnd_dir,
        #     norm0=lr_wnd_norm, 
        #     sigma_nrcs_db=lr_nrcs_std, # order: (m, M)
        #     sigma_imacs=sigma_imacs[ind],
        #     sigma_dir0=sigma_dir0[ind],
        #     sigma_norm0=sigma_norm0[ind],
        #     weight_nrcs=weight_nrcs[ind], 
        #     weight_imacs=weight_imacs[ind],
        #     window=None,
        #     pol=pol,
        #     dual_pol=dual_pol)
        # w_u, w_v, wave_dop, j1a, j1b, j1d0, u0_res, v0_res, nrcs_res, imacs_res = _res
        
        _res = retm.retrieval_2(
            lr_nrcs, 
            lr_imacs, 
            lr_cut_off, 
            dir0=lr_wnd_dir,
            norm0=lr_wnd_norm, 
            sigma_nrcs_db=1,
            sigma_imacs=sigma_imacs[ind],
            sigma_dir0=sigma_dir0[ind],
            sigma_norm0=sigma_norm0[ind],
            weight_nrcs=weight_nrcs[ind], 
            weight_imacs=weight_imacs[ind],
            window=None,
            pol=pol)

        w_u, w_v, wave_dop, j1a, j1b, j1d0 = _res

        # Try to interpolate over the missing values at the burst edges
        # REVIEW: include wave_dop in here as well?
        if ind == 0 and np.any(np.isnan(w_u)):
            w_u = tools.interpolate_nans_2d(w_u)
            w_v = tools.interpolate_nans_2d(w_v)

        # temporary storage for pyramidal retrieval
        if rfac[ind] != 1:
            w_u_tmp = np.repeat(np.repeat(w_u, rfac[ind], axis=0), rfac[ind], axis=1)
            w_v_tmp = np.repeat(np.repeat(w_v, rfac[ind], axis=0), rfac[ind], axis=1)

        else:
            w_u_tmp = w_u
            w_v_tmp = w_v

        # update first-guess wind speed and direction
        wnd_dir = np.rad2deg(np.arctan2(w_v_tmp, w_u_tmp))
        wnd_norm = np.sqrt(w_u_tmp**2 + w_v_tmp**2)

    # clear NaNs
    if mask_invalid == True:
        w_u, w_v = mask_invalid_retrieval(w_u, w_v, j1a, j1b, j1d0, threshold_j)
        # w_u, w_v = mask_invalid_nrcs(w_u, w_v, lr_nrcs, filter_nrcs_length, threshold_nrcs)

    # # apply filter to estimated Dopplers
    # max_filt_len = int(np.floor(retm.wave_doppler_corr_length / retm.grid_spacing))
    # filt_len = max_filt_len
    # filt_wave_dop = np.full(np.shape(wave_dop), np.nan)
    # for ind in range(3):
    #     filt_wave_dop[:, :, ind] = gaussian_filter(wave_dop[:, :, ind], sigma=filt_len)

    # output wind vector and wave-Dopplers
    # return w_u, w_v, wave_dop, j1a, j1b, j1d0, u0_res, v0_res, nrcs_res, imacs_res
    return w_u, w_v, wave_dop, j1a, j1b, j1d0

def retrieve_wind_pyramid(par,l1,lut,dir0=None,norm0=None):
    
    ''' Wind stress retrieval '''
    
    ### --- Prepare inputs
    pol     = 'M'
    rfac    = getattr(par,'pyramid_factor').astype(int)
    
    # Make sure l1 is sorted correctly
    l1      = tools.sort_dataset(l1)
    order   = ['az','grg','sat','pol']
    l1      = l1.transpose(*order)

    # Prepare LUT
    order   = ['w_v','w_u','incidence','iwa','pol','sat']
    lut     = lut.transpose(*order)
    lut     = tools.sort_dataset(lut)
    lut     = xr.where(np.isnan(lut), 1e3, lut)
    

    ### --- pyramidal processing, the index goes through the pyramidal levels  
    for ind in range(len(rfac)):

        # filtering applied for the pyramid levels
        print(f'process level {ind} of pyramid with {rfac[ind]} filtering')
        
        if dir0 is not None:
            l1 = l1.assign({'dir0': (('az', 'grg'), dir0)})
            
        if norm0 is not None:
            l1 = l1.assign({'norm0': (('az', 'grg'), norm0)})
        
        if rfac[ind] != 1:
            # Apply Gaussian filter to all input vars
            l1_in = downsample_dataset(l1, rfac[ind])
        
        else:
            l1_in = l1

        # Run the retrieval
        l2, wave_dop = retrieve_u10s(par, l1_in, lut, ind, progress_bar=True)

        # Try to interpolate over the missing values at the burst edges
        # REVIEW: include wave_dop in here as well?
        # if ind == 0 and np.any(np.isnan(l2['wnd_u_est'])):
        #     wnd_u = tools.interpolate_nans_2d(l2['wnd_u_est'].values,method='linear')
        #     wnd_v = tools.interpolate_nans_2d(l2['wnd_v_est'].values,method='linear')

        # update first-guess wind speed and direction
        wnd_u   = np.repeat(np.repeat(l2['wnd_u_est'].values, rfac[ind], axis=0), rfac[ind], axis=1)
        wnd_v   = np.repeat(np.repeat(l2['wnd_v_est'].values, rfac[ind], axis=0), rfac[ind], axis=1)
        
        dir0    = np.rad2deg(np.arctan2(wnd_v, wnd_u))
        norm0   = np.sqrt(wnd_u**2 + wnd_v**2)

    # clear NaNs
    if mask_invalid == True:
        wnd_u, wnd_v = mask_invalid_retrieval(wnd_u, wnd_v, j1a, j1b, j1d0, threshold_j)
        # w_u, w_v = mask_invalid_nrcs(w_u, w_v, lr_nrcs, filter_nrcs_length, threshold_nrcs)

    # apply filter to estimated Dopplers
    max_filt_len = int(np.floor(retm.wave_doppler_corr_length / retm.grid_spacing))
    # filt_len = int(max_filt_len/5)
    filt_len = max_filt_len
    filt_wave_dop = np.full(np.shape(wave_dop), np.nan)
    for ind in range(3):
        filt_wave_dop[:, :, ind] = gaussian_filter(wave_dop[:, :, ind], sigma=filt_len)

    # output wind vector and wave-Dopplers
    # return w_u, w_v, filt_wave_dop, j1a, j1b, j1d0
    return l2 

def retrieve_u10s(par, l1, lut, ind_pyramid, progress_bar=True):
    """Estimate wind using brute force loop."""
        
    # Numba does not like xarrays so we have to do without
    # xarrays/np.arrays should all be correctly sorted before being passed to this function!
       
    # Input shape
    shape_in    = l1.nrcs.values.shape
    pol         = 'M'
    
    # Observation uncertainties
    sigma_nrcs  = 10**(0.2/10) #getattr(par,'sigma_nrcs')
    sigma_macs  = getattr(par,'sigma_imacs')[ind_pyramid]
    sigma_norm0 = getattr(par,'sigma_norm0')[ind_pyramid]
    sigma_dir0  = getattr(par,'sigma_dir0')[ind_pyramid]
    
    # Observation weighting
    weight_nrcs = getattr(par,'weight_nrcs')[ind_pyramid]
    weight_macs = getattr(par,'weight_imacs')[ind_pyramid]
    
    # Solution grid
    wnd_u_grid, wnd_v_grid = np.meshgrid(lut.w_u.values,lut.w_v.values)
        
    # Initialize output
    grg_grid    = l1.grg.values
    az_grid     = l1.az.values
    wave_dop    = np.zeros([az_grid.size,grg_grid.size,3])
    l2          = xr.Dataset( 
                    data_vars={
                        'wnd_u_est': (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'wnd_v_est': (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'wave_dop':  (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'j_nrcs':    (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'j_macs':    (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'j_prior':   (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                        'j_iwa':     (('az', 'grg'), np.nan*np.ones((az_grid.shape[0], grg_grid.shape[0]))),
                    },
                    coords={
                        'az': az_grid,
                        'grg': grg_grid,
                    }
    )

    # Loop over all pixels
    pg = progress_bar
    for i in tools.progress(0, az_grid.shape[0], step=1, progress_bar=pg):
        for j in range(0,grg_grid.shape[0]):    
            
            # Do not try to invert NaNs (ie. at the burst edges)
            if not np.any(np.isnan(l1.nrcs.isel(az=i,grg=j))):
                
                incidence = l1['inc'].sel(sat='S1').isel(grg=j).values
                
                # cost function for first-guess estimate
                if 'norm0' in l1 and 'dir0' in l1:
                    wnd_u0  = l1.norm0.isel(az=i,grg=j).values * np.cos(l1.dir0.isel(az=i,grg=j)).values # make sure this is in radians
                    wnd_v0  = l1.norm0.isel(az=i,grg=j).values * np.sin(l1.dir0.isel(az=i,grg=j)).values
                    
                    j_prior = (np.sqrt((wnd_u_grid - wnd_u0)**2 + (wnd_v_grid - wnd_v0)**2) / sigma_norm0**2)
                
                else:
                    j_prior = np.zeros_like(wnd_u_grid)

                # in the first guess we assume iwa=0.84 (fully developed) as nrcs has a weak dependence on wave age
                # we take therefore a cut-off index of 0 (cut-off at fully developed sea)
                cut_off_ind = 0
                it_max      = 2
                v_ind       = -9999
                u_ind       = -9999
                
                for it in range (0,it_max):
                    
                    # LUTs have the following indices:
                    #   0: w_v 
                    #   1: w_u 
                    #   2: incidence 
                    #   3: iwa
                    #   4: pol
                    #   5: sat

                    # cost function for the NRCS
                    nrcs_obs    = l1.nrcs.isel(az=i,grg=j).sel(pol=pol)
                    var_nrcs    = (sigma_nrcs * nrcs_obs) ** 2 # scale by nrcs for speckle
                    nrcs_diff   = (lut.nrcs.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(iwa=cut_off_ind) - nrcs_obs)**2
                    j_nrcs      = np.sum(nrcs_diff * weight_nrcs**2 / var_nrcs, axis=-1)

                    # cost function for the MACS
                    if getattr(par,'normalise_imacs'):
                        macs_obs = l1.imacs.isel(az=i,grg=j).sel(pol=pol) / l1.rmacs.isel(az=i,grg=j).sel(pol=pol)
                        macs_lut = (lut.imacs.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(iwa=cut_off_ind) / 
                                    lut.rmacs.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(iwa=cut_off_ind))
                        
                    else:
                        macs_obs = l1.imacs.isel(az=i,grg=j).sel(pol=pol)
                        macs_lut = lut.imacs.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(iwa=cut_off_ind)
                                    
                    var_macs    = sigma_macs ** 2
                    macs_diff   = (macs_lut - macs_obs) ** 2
                    j_macs      = np.sum(macs_diff * weight_macs ** 2 / var_macs, axis=-1)
                    
                    # in the first round we set the iMACS cost function to nearly zero, because iMACS needs a 'good' IWA
                    cut_off_obs = l1.cut_off.isel(az=i,grg=j).sel(pol=pol)
                    
                    if it == 0:
                        j_macs  = np.zeros_like(j_nrcs)
                    
                    else:
                        # FIXME: these settings are a bit arbitrary
                        if np.logical_and(np.mean(cut_off_obs) < 70, np.mean(cut_off_obs) > 0):
                            j_macs  = np.zeros_like(j_nrcs)
                    
                    # total cost function (NRCS + iMACS + first guess)
                    j1 = j_nrcs + j_macs + j_prior

                    # Get best overall fit
                    try:
                        v_ind, u_ind = np.unravel_index(np.nanargmin(j1), j1.shape)
                        
                    except(ValueError):
                        v_ind = -9999
                        u_ind = -9999    
                        
                    # find an updated estimate of the iwa from the cut-off and iterate one more time
                    cut_off_ind = 0
                    if it == 0 and v_ind !=-9999:
                        j2 = np.sum((lut.cut_off.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(w_v=v_ind, w_u=u_ind) - cut_off_obs) ** 2, axis=-1)
                        
                        if np.mean(cut_off_obs) < 70:
                            j2=np.sum((lut.cut_off.sel(incidence=incidence,method='nearest').sel(pol=pol).isel(w_v=v_ind, w_u=u_ind) - np.ones(3)*70) ** 2, axis=-1)
                            
                        cut_off_ind = np.argmin(j2.values)

                        # for whenever you do not want to use the cutoff (in par file set no_iwa=1)
                        if getattr(par,'no_iwa') == 1:
                            cut_off_ind = 0

                # get stress-equivalent wind speed
                if v_ind == -9999:
                    print('Could not find solution')
                    
                else:
                    l2['wnd_u_est'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}] = wnd_u_grid[v_ind,u_ind]
                    l2['wnd_v_est'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}] = wnd_v_grid[v_ind,u_ind]
                    l2['j_nrcs'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}]    = j_nrcs[v_ind,u_ind]
                    l2['j_macs'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}]    = j_macs[v_ind,u_ind]
                    l2['j_prior'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}]   = j_prior[v_ind,u_ind]
                    l2['j_iwa'].loc[{'az':az_grid[i], 'grg':grg_grid[j]}]     = j2[cut_off_ind].values
                    
                    # get wave-Doppler
                    wave_dop[i,j,:] = lut.dop.isel(w_v=v_ind, w_u=u_ind, iwa=cut_off_ind).sel(incidence=incidence,method='nearest').sel(pol=pol).values
                    
    return l2, wave_dop

def retrieve_tsc(l1: xr.Dataset, retm, wave_dop: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ''' TSC retrieval '''
    
    # wave_dop[wave_dop == 0] = np.nan

    dop = l1['dop'].sel(pol='M').values
   
    tscv, a, b025 = retm.tscv(dop, wave_dop, s1_weight=0.25)

    # Run the TSC estimation disregarding any wave-Doppler
    # This approach may be advantageous when considering current gradients (vorticity)
    tscv_no_wnd, _, _ = retm.tscv(dop, np.zeros_like(wave_dop), s1_weight=0.25)
    return tscv[:, :, 0], tscv[:, :, 1], tscv_no_wnd[:, :, 0], tscv_no_wnd[:, :, 1]

def resample_l1c(dic_l1,par):
    # the imacs and cutoff have to be resampled as they are generated on a lower resolution than the NRCS

    filt_type   = getattr(par,'filt_type')
    filt_macs   = getattr(par,'filt_macs')
    filt_cutoff = getattr(par,'filt_cutoff')

    for key, value in dic_l1.items():
        
        if key == 'cut_off' or key == 'imacs':
            resampled_array = np.zeros_like(dic_l1["nrcs"])

            for i_sat in range(value.shape[2]):
                for i_pol in range(value.shape[3]):

                    # this gives the opportunity to filter the imacs and cutoff before resampling
                    if filt_macs != None and key == 'imacs':

                        if filt_type == 'median':
                            dic_l1[key][..., i_sat, i_pol] = median_filter(dic_l1[key][..., i_sat, i_pol],
                                                                           (filt_macs, filt_macs)
                                                                           )
                        else:
                            sig     = filt_macs*1.
                            n       = np.arange(-3 * sig, 3 * sig + 1)
                            filt    = np.outer(np.exp(-0.5 * n ** 2 / sig ** 2), np.exp(-0.5 * n ** 2 / sig ** 2))
                            filt    = filt / np.sum(filt)
                            dic_l1[key][..., i_sat, i_pol]=conv2(dic_l1[key][..., i_sat, i_pol],filt,'same')

                    if filt_cutoff != None and key == 'cut_off':
                        if filt_type == 'median':
                            dic_l1[key][..., i_sat, i_pol] = median_filter(dic_l1[key][..., i_sat, i_pol],
                                                                           (filt_cutoff, filt_cutoff)
                                                                           )
                        else:
                            sig     = filt_cutoff*1.
                            n       = np.arange(-3 * sig, 3 * sig + 1)
                            filt    = np.outer(np.exp(-0.5 * n ** 2 / sig ** 2), np.exp(-0.5 * n ** 2 / sig ** 2))
                            filt    = filt / np.sum(filt)
                            dic_l1[key][..., i_sat, i_pol]=conv2(dic_l1[key][..., i_sat, i_pol],filt,'same')

                    # this removes the iwa dependence, so that cut_off is not used in the minimization
                    if getattr(par,'no_iwa') == 1 and key == 'cut_off':
                        dic_l1[key][..., i_sat, i_pol]=0
                        print('Warning! No iwa considered. Only for retrieval type 2.')

                    # resampling of the imacs and cutoff
                    resampled_array[..., i_sat, i_pol] = dr_resample.lincongrid2d(dic_l1[key][..., i_sat, i_pol], 
                                                                                  dic_l1["nrcs"].shape[0:2]
                                                                                  )
            dic_l1[key] = resampled_array

    return dic_l1

def conv2(x, y, mode='same'):
    return np.rot90(convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)

def downsample_dataset(ds_in, factor: int):
    sigma_xy = factor * 1.5

    def smooth_var(x):
        # Build sigma per dimension
        sigma = [
            sigma_xy if dim in ("az", "grg") else 0
            for dim in x.dims
        ]

        return xr.apply_ufunc(
            gaussian_filter,
            x,
            kwargs={"sigma": tuple(sigma)},
            dask="parallelized",
            output_dtypes=[x.dtype],
        )

    ds_smoothed = ds_in.map(smooth_var)

    ds_out = ds_smoothed.isel(
        az=slice(None, None, factor),
        grg=slice(None, None, factor),
    )

    return ds_out
