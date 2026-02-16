import os
import numpy as np
import xarray as xr
import logging
from typing import Tuple
from scipy.ndimage import gaussian_filter
from scipy.signal import medfilt
from scipy.ndimage import median_filter
from scipy.signal import convolve2d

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
    lut_pattern     = getattr(par,'lut_pattern')
    sat             = ['S1','HA','HB']
    pol             = ['m','M']
    lut             = xr.Dataset(coords={'sat': sat,'pol': pol})
    
    for prod in ('nrcs', 'dop', 'imacs', 'cut_off'):
        lut_file    = f'{prod}_{lut_pattern}'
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
    
    filt_cutoff = getattr(par,'filt_cutoff')
    filt_macs   = getattr(par,'filt_macs')
    
    l1 = xr.Dataset()
    # -- Read dirs
    l1b_dir     = os.path.join(l1_dir,'L1b')
    l1c_dir     = os.path.join(l1_dir,'L1c')
    contents    = os.listdir(l1b_dir)

    # -- NRCS
    idx         = int(np.where(np.array([s.find('NRCS') for s in contents]) == 0)[0])
    nrcs_file   = contents[idx]
    l1          = xr.merge([l1,xr.open_dataset(os.path.join(l1b_dir,nrcs_file))],compat='override',combine_attrs='override')
    shape_l1b   = [l1.sizes['az'],l1.sizes['grg']]

    # -- Doppler
    idx         = int(np.where(np.array([s.find('GDC') for s in contents]) == 0)[0])
    dop_file    = contents[idx]
    l1          = xr.merge([l1,xr.open_dataset(os.path.join(l1b_dir,dop_file))],compat='override',combine_attrs='override')
    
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
    l1          = l1.assign({"macs": (("az","grg","sat","pol"),    np.nan*np.ones_like(l1['nrcs'].values) 
                                                              + 1j*np.nan*np.ones_like(l1['nrcs'].values) )})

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
            macs = rmacs_resamp + 1j*imacs_resamp
            l1['macs'].loc[dict(sat=sat,pol=pol)] = macs

    # Make sure everything is sorted correctly
    l1      = tools.sort_dataset(l1)
    order   = ['az','grg','sat','pol']
    l1      = l1.transpose(*order)

    return l1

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
    
    nrcs            = lut['nrcs']
    dop             = lut['dop']
    imacs           = lut['macs'] # Complex valued
    # imacs           = np.imag(lut['macs'])
    cut_off         = lut['cut_off']

    # LUT interpolation deltas
    dspd            = getattr(par,'dspd')
    duvec           = getattr(par,'duvec')
    dx              = getattr(par,'dx')
    daz             = getattr(par,'daz')
    dinc            = getattr(par,'dinc')

    fwdm = FwdModelRIM(
        nrcs, 
        dop, 
        imacs, 
        cut_off, 
        daz=daz,
        dinc=dinc,
        dspd=dspd,
        duvec=duvec,
        model="RIM", 
        sigma_nrcs_db=getattr(par,'sigma_nrcs_db')
    )

    # Instantiate retrieval model
    retm = RetrievalModel(
        fwdm, 
        obs_geo.concordia, 
        obs_geo.discordia,
        grid_spacing=dx, 
        cartesian=True,
        f0=getattr(par,'f0')
    )

    return fwdm, retm


def mask_invalid_retrieval(
    w_u: np.ndarray, 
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


def mask_invalid_nrcs(
    w_u: np.ndarray, 
    w_v: np.ndarray, 
    nrcs: np.ndarray,
    filter_factor: int, 
    threshold_nrcs: float):
    """ Mask values where nrcs for S1 is outside the valid range """
    
    if (filter_factor % 2) == 0:
        filter_factor += 1
    
    for ind in range(3):
        nrcs_db = drtls.db(nrcs[ind,...])
        lr_nrcs_db = medfilt(nrcs_db, filter_factor)
        hr_nrcs_db = nrcs_db - lr_nrcs_db

        w_u[np.where(hr_nrcs_db > threshold_nrcs)] = np.nan
        w_v[np.where(hr_nrcs_db > threshold_nrcs)] = np.nan
        
    return w_u, w_v


def filter_nrcs(
    nrcs: np.ndarray, 
    wnd_dir: np.ndarray, 
    wnd_norm: np.ndarray,
    imacs: np.ndarray, 
    cut_off: np.ndarray, 
    incm: np.ndarray, 
    rfac: int):
    
    # Works for both single and dual-pol

    tmp = nan_gaussian_filter(nrcs, sigma=(rfac / 2), axes=(0,1))
    lr_nrcs = tmp[::rfac, ::rfac, ...]
    
    if np.iscomplexobj(imacs):
        tmp_r = nan_gaussian_filter(np.real(imacs), sigma=(rfac / 2), axes=(0,1))
        tmp_i = nan_gaussian_filter(np.imag(imacs), sigma=(rfac / 2), axes=(0,1))
        lr_imacs = tmp_r[::rfac, ::rfac, ...] + 1j*tmp_i[::rfac, ::rfac, ...]
    else: 
        tmp = nan_gaussian_filter(imacs, sigma=(rfac / 2), axes=(0,1))
        lr_imacs = tmp[::rfac, ::rfac, ...]

    tmp = nan_gaussian_filter(cut_off, sigma=(rfac / 2), axes=(0,1))
    lr_cut_off = tmp[::rfac, ::rfac, ...]

    tmp = nan_gaussian_filter(wnd_dir, sigma=(rfac / 2), axes=(0,1))
    lr_wnd_dir = tmp[::rfac, ::rfac]
    
    tmp = nan_gaussian_filter(wnd_norm, sigma=(rfac / 2), axes=(0,1))
    lr_wnd_norm = tmp[::rfac, ::rfac]
    
    lr_incm = incm[::rfac]
    
    return lr_nrcs, lr_wnd_dir, lr_wnd_norm, lr_imacs, lr_incm, lr_cut_off


def retrieve_wind(
    l1,
    retm, 
    norm0,
    dir0,
    par):
    
    ''' Wind stress retrieval '''
    # Read parameters
    rfac                = np.atleast_1d(np.asarray(getattr(par,'pyramid_factor')).astype(int))
    threshold_cost      = getattr(par,'threshold_cost')
    threshold_nrcs      = getattr(par,'threshold_nrcs')
    filter_nrcs_length  = getattr(par,'filter_nrcs_length')
    
    # Move to cfg file
    # pol                 = 'M' 
    pol                 = 'dual' 
    output_filt_len     = None
    
    # Make sure everything is sorted correctly
    l1          = tools.sort_dataset(l1)
    order       = ['az','grg','sat','pol']
    l1          = l1.transpose(*order)

    if pol == 'dual':
        nrcs        = l1['nrcs'].values
        imacs       = l1['macs'].values
        cut_off     = l1['cut_off'].values
    else:
        nrcs        = l1['nrcs'].sel(pol=pol).values
        imacs       = l1['macs'].sel(pol=pol).values
        cut_off     = l1['cut_off'].sel(pol=pol).values
        
    inc = l1['inc'].sel(sat='S1').values
    
    # Dummy values which should not be used
    if dir0 is None:
        dir0    = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)
    if norm0 is None:
        norm0   = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)

    wnd_dir0    = dir0.copy()
    wnd_norm0   = norm0.copy()

    # pyramidal processing, the index goes through the pyramidal levels
    for ind in range(len(rfac)):

        # filtering applied for the pyramid levels
        print(f'Process level {ind} of pyramid with {rfac[ind]} filtering')
        
        if rfac[ind] != 1:
            _res = filter_nrcs(nrcs, wnd_dir0, wnd_norm0, imacs, cut_off, retm.incm_ind, rfac[ind])
            lr_nrcs, lr_wnd_dir0, lr_wnd_norm0, lr_imacs, retm.incm_ind_lr, lr_cut_off = _res
            lr_inc = inc[::rfac[ind]]
        
        else:
            lr_nrcs             = nrcs.copy()
            lr_wnd_dir0         = wnd_dir0.copy()
            lr_wnd_norm0        = wnd_norm0.copy()
            lr_imacs            = imacs.copy()
            lr_cut_off          = cut_off.copy()
            retm.incm_ind_lr    = retm.incm_ind.copy()
            lr_inc              = inc.copy()

        _res = retm.retrieval_2(
            lr_nrcs, 
            lr_imacs, 
            lr_cut_off,
            lr_inc, 
            lr_wnd_dir0,
            lr_wnd_norm0, 
            ind,
            pol,
            par
        )
        
        wnd_u, wnd_v, wave_dop, j1a, j1b, j1d0 = _res

        # Try to interpolate over the missing values at the burst edges
        # if ind == 0 and np.any(np.isnan(w_u)):
        #     w_u = tools.interpolate_nans_2d(w_u)
        #     w_v = tools.interpolate_nans_2d(w_v)

        # temporary storage for pyramidal retrieval
        if rfac[ind] != 1:
            wnd_u_tmp = np.repeat(np.repeat(wnd_u, rfac[ind], axis=0), rfac[ind], axis=1)
            wnd_v_tmp = np.repeat(np.repeat(wnd_v, rfac[ind], axis=0), rfac[ind], axis=1)

        else:
            wnd_u_tmp = wnd_u
            wnd_v_tmp = wnd_v

        # update first-guess wind speed and direction
        wnd_dir0     = np.arctan2(wnd_v_tmp, wnd_u_tmp)
        wnd_norm0    = np.sqrt(wnd_u_tmp**2 + wnd_v_tmp**2)

    # clear NaN's
    # if threshold_cost is not None:
    #     wnd_u, wnd_v = mask_invalid_retrieval(wnd_u, wnd_v, j1a, j1b, j1d0, threshold_cost)
    #     if pol == 'dual':
    #         wnd_u, wnd_v = mask_invalid_nrcs(wnd_u, wnd_v, lr_nrcs[...,1], filter_nrcs_length, threshold_nrcs)
    #     else:
    #         wnd_u, wnd_v = mask_invalid_nrcs(wnd_u, wnd_v, lr_nrcs, filter_nrcs_length, threshold_nrcs)

    # apply filter to estimated Dopplers
    if output_filt_len is not None:
        wave_dop    = nan_gaussian_filter(wave_dop, sigma=output_filt_len, axes=(0,1))
        wnd_u       = nan_gaussian_filter(wnd_u, sigma=output_filt_len, axes=(0,1))    
        wnd_v       = nan_gaussian_filter(wnd_v, sigma=output_filt_len, axes=(0,1))

    # output wind vector and wave-Dopplers
    return wnd_u, wnd_v, wave_dop


def retrieve_tsc(
    l1: xr.Dataset, 
    retm, 
    wave_dop: np.ndarray,
    par):
    ''' TSC retrieval '''
    
    # pol = getattr(par,'pol')
    
    pol = 'dual'
    
    
    wave_dop[wave_dop == 0] = np.nan

    if pol == 'dual':
        obs_dop = l1['dop'].sel(pol='M').values
        # wave_dop = wave_dop[:,:,:,1]
    else:
        obs_dop = l1['dop'].sel(pol='M').values
   
    tscv, a, b025 = retm.tscv(obs_dop, wave_dop, s1_weight=0.25)

    # Run the TSC estimation disregarding any wave-Doppler
    # This approach may be advantageous when considering current gradients (vorticity)
    tscv_no_wnd, _, _ = retm.tscv(obs_dop, np.zeros_like(wave_dop), s1_weight=0.25)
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

def nan_gaussian_filter(data, sigma, axes=(0,1)):
    mask = np.isfinite(data).astype(float)
    data_filled = np.nan_to_num(data, nan=0.0)

    num = gaussian_filter(data_filled, sigma=sigma, mode='nearest', axes=axes)
    den = gaussian_filter(mask,        sigma=sigma, mode='nearest', axes=axes)

    with np.errstate(invalid='ignore', divide='ignore'):
        result = num / den
        result[den == 0] = np.nan

    return result