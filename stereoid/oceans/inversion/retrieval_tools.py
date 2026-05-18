import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import medfilt
from scipy.signal import convolve2d
import xarray as xr

from drama.utils.filtering import smooth1d # type: ignore
import drama.utils as drtls # type: ignore

import stereoid.utils.tools as tools
from stereoid.oceans import RetrievalModel, FwdModelRIM

xr.set_options(use_new_combine_kwarg_defaults=True)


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
    w_u, 
    w_v,
    wave_dop, 
    j1a,
    j1b,
    j1d0, 
    threshold_j,
):
    """Mask invalid values when values retrieved are outside the range of the
    LUTs"""
        
    w_u[np.where(j1a > threshold_j)] = np.nan
    w_v[np.where(j1a > threshold_j)] = np.nan
    wave_dop[np.where(j1a > threshold_j)] = np.nan
    
    w_u[np.where(j1b > threshold_j)] = np.nan
    w_v[np.where(j1b > threshold_j)] = np.nan
    wave_dop[np.where(j1b > threshold_j)] = np.nan
    
    w_u[np.where(j1d0 > threshold_j)] = np.nan
    w_v[np.where(j1d0 > threshold_j)] = np.nan
    wave_dop[np.where(j1d0 > threshold_j)] = np.nan
    
    return w_u, w_v, wave_dop


def mask_invalid_nrcs(
    w_u, 
    w_v, 
    nrcs,
    filter_factor, 
    threshold_nrcs
):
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
    nrcs, 
    wnd_dir, 
    wnd_norm,
    imacs, 
    cut_off, 
    incm, 
    rfac,
    cov,
    dop = None,
):
    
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

    wnd_u = wnd_norm * np.cos(wnd_dir)
    wnd_v = wnd_norm * np.sin(wnd_dir)
    tmp_u = nan_gaussian_filter(wnd_u, sigma=(rfac / 2), axes=(0,1))
    tmp_v = nan_gaussian_filter(wnd_v, sigma=(rfac / 2), axes=(0,1))
    
    tmp_n = np.sqrt(tmp_u**2+tmp_v**2)
    lr_wnd_norm = tmp_n[::rfac, ::rfac]
    
    tmp_d = np.arctan2(tmp_v,tmp_u)
    lr_wnd_dir = tmp_d[::rfac, ::rfac]
    
    lr_incm = incm[::rfac]
    
    if cov is not None:
        tmp = nan_gaussian_filter(cov, sigma=(rfac / 2), axes=(0,1))
        lr_cov = tmp[::rfac, ::rfac]
    else:
        lr_cov = None        
    
    if dop is not None:
        tmp = nan_gaussian_filter(dop, sigma=(rfac / 2), axes=(0,1))
        lr_dop = tmp[::rfac, ::rfac]
    else:
        lr_dop = None
        
    return lr_nrcs, lr_wnd_dir, lr_wnd_norm, lr_imacs, lr_incm, lr_cut_off, lr_cov, lr_dop


def retrieve_wind(
    l1,
    retm, 
    norm0,
    dir0,
    par):
    
    ''' Wind stress retrieval '''
    # Read parameters
    rfac        = np.atleast_1d(np.asarray(getattr(par,'pyramid_factor')).astype(int))
    pol         = getattr(par,'pol')
    
    # Move to cfg file
    # output_filt_len     = 3
    output_filt_len     = None
    
    
    # Make sure everything is sorted correctly
    l1          = tools.sort_dataset(l1)
    order       = ['az','grg','sat','pol']
    l1          = l1.transpose(*order)
    inc         = l1['inc'].sel(sat='S1').values
    lat         = l1['lat'].mean().values
    az          = l1['az'].values
    grg         = l1['grg'].values
    nrcs        = l1['nrcs']
    imacs       = l1['macs']
    cut_off     = l1['cut_off']
    dop         = l1['dop']
    if pol == 'dual':
        cov     = l1['cov_r'] # Imag component is just speckle
        nrcs    = xr.merge([nrcs, cov])
    else:
        cov     = None
    
    # Dummy values which should not be used
    if dir0 is None or norm0 is None:
        dir0    = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)
        norm0   = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)
    else:
        mask    = xr.DataArray((norm0 < 4), dims=('az', 'grg'))
        nrcs    = nrcs.where(~mask)
        
    wnd_dir0    = dir0.copy()
    wnd_norm0   = norm0.copy()
    tscv        = None
    wnd_u       = np.zeros_like(dir0)
    wnd_v       = np.zeros_like(dir0)
    wave_dop    = np.zeros_like(dir0)
    j1a         = np.zeros_like(dir0)
    j1b         = np.zeros_like(dir0)
    j1d0        = np.zeros_like(dir0)
    l2_out      = dict()
    
    # Filter regions where the forward model has failed
    # Wave breaking fraction cannot physically be > 1, very unlikely to be > 0.5
    if 'q' in l1:
        mask = (l1['q'] >= 1)
        nrcs = nrcs.where(~mask)
    
    # Filter NRCS by pol ratio
    pol_ratio   = nrcs.sel(pol='m')/nrcs.sel(pol='M')
    mask        = (pol_ratio > 0.1).any(dim=('sat')) # -10 dB
    nrcs        = nrcs.where(~mask)
    
    # Filter by min/max NRCS
    # nrcs    = nrcs.where(10*np.log10(nrcs.sel(pol='M')) > -25)
    # nrcs    = nrcs.where(10*np.log10(nrcs.sel(pol='M')) < -9)

    if pol == 'dual':
        cov     = nrcs['cov_r'].values
        nrcs    = nrcs['nrcs'].values
    else:
        nrcs    = nrcs.values
    imacs   = imacs.values
    cut_off = cut_off.values
    dop     = dop.values

    # pyramidal processing, the index goes through the pyramidal levels
    for ind in range(len(rfac)):

        # filtering applied for the pyramid levels
        print(f'Process level {ind} of pyramid with {rfac[ind]} filtering')
        
        if rfac[ind] != 1:
            _res = filter_nrcs(nrcs, wnd_dir0, wnd_norm0, imacs, cut_off, retm.incm_ind, rfac[ind], cov, dop)
            lr_nrcs, lr_wnd_dir0, lr_wnd_norm0, lr_imacs, retm.incm_ind_lr, lr_cut_off, lr_cov, lr_dop = _res
            lr_inc  = inc[::rfac[ind]]
            lr_az   = az[::rfac[ind]]
            lr_grg  = grg[::rfac[ind]]
        
        else:
            lr_nrcs             = nrcs.copy()
            lr_wnd_dir0         = wnd_dir0.copy()
            lr_wnd_norm0        = wnd_norm0.copy()
            lr_imacs            = imacs.copy()
            lr_cut_off          = cut_off.copy()
            retm.incm_ind_lr    = retm.incm_ind.copy()
            lr_inc              = inc.copy()
            if cov is not None:
                lr_cov          = cov.copy()
            else:
                lr_cov          = None
            if dop is not None:
                lr_dop          = dop.copy()
            else:
                lr_dop          = None

        l2_out = retm.retrieval_2(
            lr_nrcs, 
            lr_imacs, 
            lr_cut_off,
            lr_cov,
            lr_dop,
            lr_inc, 
            lr_wnd_dir0,
            lr_wnd_norm0,
            tscv, 
            ind,
            pol,
            lat,
            par
        )
        
        wnd_u       = l2_out['wnd_u']
        wnd_v       = l2_out['wnd_v']
        wave_dop    = l2_out['wave_dop']
        j1a         = l2_out['j1a']
        j1b         = l2_out['j1b']
        j1d0        = l2_out['j1d0']

        # temporary storage for pyramidal retrieval
        if rfac[ind] != 1:
            lr_ds = xr.Dataset(
                data_vars = {
                    'wnd_u': (('az','grg'), wnd_u),
                    'wnd_v': (('az','grg'), wnd_v),
                },
                coords = {
                    'az': lr_az,
                    'grg': lr_grg,
                }
            )
            
            ds_tmp = lr_ds.interp(az=az, grg=grg)
            wnd_u_tmp = ds_tmp['wnd_u'].values
            wnd_v_tmp = ds_tmp['wnd_v'].values
            
        else:
            wnd_u_tmp   = wnd_u
            wnd_v_tmp   = wnd_v
            
            # # first estimate of TSC
            # if pol == 'dual':
            #     tscv, _, _  = retm.tscv(dop[:,:,:,1], wave_dop, s1_weight=0.25)

        # update first-guess wind speed and direction
        wnd_dir0     = np.arctan2(wnd_v_tmp, wnd_u_tmp)
        wnd_norm0    = np.sqrt(wnd_u_tmp**2 + wnd_v_tmp**2)

    # mask invalid retrievals
    wnd_u, wnd_v, wave_dop = mask_invalid_retrieval(wnd_u, wnd_v, wave_dop, j1a, j1b, j1d0, getattr(par,'threshold_cost'))

    # apply filter to estimated Dopplers
    if output_filt_len is not None:
        wave_dop    = nan_gaussian_filter(wave_dop, sigma=output_filt_len, axes=(0,1))
        wnd_u       = nan_gaussian_filter(wnd_u, sigma=output_filt_len, axes=(0,1))    
        wnd_v       = nan_gaussian_filter(wnd_v, sigma=output_filt_len, axes=(0,1))

    l2_out['wnd_u'] = wnd_u
    l2_out['wnd_v'] = wnd_v
    l2_out['wave_dop'] = wave_dop

    # output wind vector, wave-Doppler, and cost functions
    return l2_out


def retrieve_tsc(
    l1, 
    retm, 
    wave_dop,
    par
):
    ''' TSC retrieval '''
    
    obs_dop = l1['dop'].sel(pol='M').values
    tscv, a, b025 = retm.tscv(obs_dop, wave_dop, s1_weight=0.25)

    # Run the TSC estimation disregarding any wave-Doppler
    # This approach may be advantageous when considering current gradients (vorticity)
    tscv_no_wnd, _, _ = retm.tscv(obs_dop, np.zeros_like(wave_dop), s1_weight=0.25)
    return tscv[:, :, 0], tscv[:, :, 1], tscv_no_wnd[:, :, 0], tscv_no_wnd[:, :, 1]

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

def smooth2d(data: np.ndarray, s: int) -> np.ndarray:
    return smooth1d(smooth1d(data, s, axis=0), s, axis=1)