import numpy as np
from scipy.constants import g
from scipy.signal import medfilt
import xarray as xr
import matplotlib.pyplot as plt

import drama.utils as drtls # type: ignore
from drama import constants as cnst # type: ignore
from drama.geo.bistatic_pol import CompanionPolarizations # type: ignore
import stereoid.utils.tools as tools
import stereoid.oceans.forward_models.lut_tools as lut_tools
import stereoid.polarimetry.pol_rotations as polrot

xr.set_options(use_new_combine_kwarg_defaults=True)

def retrieve_wind(
    l1,
    lut, 
    norm0,
    dir0,
    par
):
    """Retrieve wind vectors and wave Doppler from L1 observations and a GMF.

    Parameters
    ----------
    l1 : xarray.Dataset
        L1b observations and resampled L1c MACS/cutoff fields.
    lut : xarray.Dataset
        Prepared Cartesian GMF lookup table.
    norm0 : numpy.ndarray or None
        Initial wind-speed prior in metres per second.
    dir0 : numpy.ndarray or None
        Initial wind-direction prior in radians.
    par : drama.io.cfg.ConfigFile
        Retrieval settings including polarization, pyramid factors, weights,
        uncertainties, and validity thresholds.

    Returns
    -------
    dict
        Retrieved ``wnd_u``, ``wnd_v``, and ``wave_dop`` arrays, together with
        residuals and retrieval cost fields from the final pyramid level.

    The function estimates wind speed and wave_Doppler based on L1 Harmony SAR observables. 
    The retrieval can be run in a single-pol or dual-pol mode. 
    Wind components are aligned with the SAR reference frame.
    Additionally, it filters invalid observations, performs the configured
    coarse-to-fine retrieval, updates the wind prior between levels, and masks
    solutions with excessive residual costs.
    """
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
    inc         = np.degrees(l1['inc'].sel(sat='S1').values)
    lat         = l1['lat'].mean().values
    az          = l1['az'].values
    grg         = l1['grg'].values
    
    # Filter regions where the forward model has failed
    # Forward model is invalid below 4 m/s wind
    if norm0 is not None:
        mask    = xr.DataArray(np.asarray(norm0) < 4, dims=('az', 'grg'))
        l1      = l1.where(~mask)
    
    # Wave breaking fraction cannot physically be >= 1, very unlikely to be > 0.2
    if 'q' in l1:
        mask    = l1['q'] >= 1
        l1      = l1.where(~mask)
    
    # Filter NRCS by pol ratio
    pol_ratio   = l1['nrcs'].sel(pol='m')/l1['nrcs'].sel(pol='M')
    mask        = (pol_ratio > 0.1).any(dim=('sat')) # -10 dB
    l1          = l1.where(~mask)

    # Extracted after masking so failed/filtered pixels are NaN here too, not just in nrcs
    macs        = l1['macs'].values
    cut_off     = l1['cut_off'].values
    dop         = l1['dop'].values
    nrcs        = l1['nrcs']
    
    if pol == 'dual':
        cov     = l1['cov_r']  # signed real part; imag component is just speckle
    else:
        cov     = None
    
    # Dummy values which should not be used
    if dir0 is None or norm0 is None:
        dir0    = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)
        norm0   = np.zeros_like(l1['nrcs'].isel(sat=0,pol=0).values)
    
    nrcs        = nrcs.values    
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

    # pyramidal processing, the index goes through the pyramidal levels
    for ind in range(len(rfac)):

        # filtering applied for the pyramid levels
        print(f'Process level {ind} of pyramid with {rfac[ind]} filtering')
        
        if rfac[ind] != 1:
            _res = filter_nrcs(nrcs, wnd_dir0, wnd_norm0, macs, cut_off, inc, rfac[ind], cov, dop)
            lr_nrcs, lr_wnd_dir0, lr_wnd_norm0, lr_macs, _, lr_cut_off, lr_cov, lr_dop = _res
            lr_inc  = inc[::rfac[ind]]
            lr_az   = az[::rfac[ind]]
            lr_grg  = grg[::rfac[ind]]
        
        else:
            lr_nrcs             = nrcs.copy()
            lr_wnd_dir0         = wnd_dir0.copy()
            lr_wnd_norm0        = wnd_norm0.copy()
            lr_macs             = macs.copy()
            lr_cut_off          = cut_off.copy()
            lr_inc              = inc.copy()
            if cov is not None:
                lr_cov          = cov.copy()
            else:
                lr_cov          = None
            if dop is not None:
                lr_dop          = dop.copy()
            else:
                lr_dop          = None
        
        l2_out = retrieval_3(
            lut,
            lr_nrcs, 
            lr_macs, 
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

        # update first-guess wind speed and direction
        wnd_dir0     = np.arctan2(wnd_v_tmp, wnd_u_tmp)
        wnd_norm0    = np.sqrt(wnd_u_tmp**2 + wnd_v_tmp**2)

    # mask invalid retrievals
    wnd_u, wnd_v, wave_dop = mask_invalid_retrieval(wnd_u, wnd_v, wave_dop, j1a, j1b, j1d0, getattr(par,'threshold_cost'))

    # apply filter to estimated Dopplers
    if output_filt_len is not None:
        wave_dop    = tools.nan_gaussian_filter(wave_dop, sigma=output_filt_len, axes=(0,1))
        wnd_u       = tools.nan_gaussian_filter(wnd_u, sigma=output_filt_len, axes=(0,1))    
        wnd_v       = tools.nan_gaussian_filter(wnd_v, sigma=output_filt_len, axes=(0,1))

    l2_out['wnd_u'] = wnd_u
    l2_out['wnd_v'] = wnd_v
    l2_out['wave_dop'] = wave_dop

    # output wind vector, wave-Doppler, and cost functions
    return l2_out

def retrieval_3(
    lut,
    nrcs_in,
    macs,
    cut_off,
    cov,
    dop_in,
    inc,
    dir0,
    norm0,
    tscv,
    pyramid_ind,
    pol,
    lat,
    par,
):
    """Find per-pixel wind and inverse wave age by minimizing GMF residuals.

    Parameters
    ----------
    lut : xarray.Dataset
        Prepared Cartesian GMF, with a polarization selection applied for
        single-polarization retrieval.
    nrcs_in, macs, cut_off, cov, dop_in : numpy.ndarray
        L1 NRCS, complex MACS, cutoff, optional covariance, and Doppler data.
    inc : numpy.ndarray
        Incidence angle by range sample, in degrees.
    dir0, norm0 : numpy.ndarray
        Wind-direction (radians) and wind-speed prior arrays.
    tscv : numpy.ndarray or None
        Optional current-velocity prior; currently passed as ``None`` here.
    pyramid_ind : int
        Current pyramid level, used to select weights and uncertainties.
    pol : {'M', 'm', 'dual'}
        Polarization retrieval mode.
    lat : numpy.ndarray or float
        Mean scene latitude, used by the retrieval model.
    par : drama.io.cfg.ConfigFile
        Retrieval thresholds, uncertainties, weights, and related settings.

    Returns
    -------
    dict
        Wind components, wave Doppler, retrieval costs, prior errors, and
        observable residual arrays; dual-pol mode includes decomposition data.

    The function searches the LUT wind grid for minimum weighted NRCS, Doppler,
    MACS, cutoff, and prior costs at each valid pixel.
    """

    # Parameters
    ind             = min(pyramid_ind, 1)
    sigma_nrcs_db   = getattr(par, "sigma_nrcs_db")
    sigma_dop       = np.atleast_1d(np.asarray(getattr(par, "sigma_dop")))[ind]
    sigma_macs      = np.atleast_1d(np.asarray(getattr(par, "sigma_imacs")))[ind]
    sigma_norm0     = np.atleast_1d(np.asarray(getattr(par, "sigma_norm0")))[ind]
    weight_macs     = getattr(par, "weight_imacs")[ind]
    weight_nrcs     = getattr(par, "weight_nrcs")[ind]
    weight_dop      = getattr(par, "weight_dop")
    sigma_nrcs_scl  = 10 ** (sigma_nrcs_db / 10) - 1
    
    # Initialize outputs
    shp_in          = nrcs_in.shape
    n_pix           = shp_in[0] * shp_in[1]
    n_sat           = shp_in[2]
    wnd_u           = np.full(n_pix, np.nan, dtype=np.float32)
    wnd_v           = np.full(n_pix, np.nan, dtype=np.float32)
    wave_dop        = np.full((n_pix, n_sat), np.nan, dtype=np.float32)
    iwa             = np.full(n_pix, np.nan, dtype=np.float32)
    j1amat          = np.full(n_pix, np.nan, dtype=np.float32)
    j1bmat          = np.full(n_pix, np.nan, dtype=np.float32)
    j1cmat          = np.full(n_pix, np.nan, dtype=np.float32)
    j1d0mat         = np.full(n_pix, np.nan, dtype=np.float32)
    u0_err_mat      = np.full(n_pix, np.nan, dtype=np.float32)
    v0_err_mat      = np.full(n_pix, np.nan, dtype=np.float32)
    nrcs_err_mat    = np.full((n_pix, n_sat), np.nan, dtype=np.float32)
    dop_err_mat     = np.full((n_pix, n_sat), np.nan, dtype=np.float32)
    macs_err_mat    = np.full((n_pix, n_sat), np.nan, dtype=np.float32)
    coff_err_mat    = np.full((n_pix, n_sat), np.nan, dtype=np.float32)

    if pol == "M":
        pol_ind     = 1
        nrcs        = nrcs_in[:, :, :, pol_ind]
        dop         = dop_in[:, :, :, pol_ind]
        macs        = macs[:, :, :, pol_ind]
        cut_off     = cut_off[:, :, :, pol_ind]
        lut         = lut.sel(pol=pol)
        nrcs_f      = nrcs.reshape(n_pix, n_sat)

    elif pol == "m":
        pol_ind     = 0
        nrcs        = nrcs_in[:, :, :, pol_ind]
        dop         = dop_in[:, :, :, pol_ind]
        macs        = macs[:, :, :, pol_ind]
        cut_off     = cut_off[:, :, :, pol_ind]
        lut         = lut.sel(pol=pol)
        nrcs_f      = nrcs.reshape(n_pix, n_sat)
    
    elif pol == "dual":
        # Pol decomposition of L1 observables
        print('Applying pol decomposition')
        
        nrcs_MM_r, nrcs_s, nrcs_Mm = pol_decomposition_nrcs(nrcs_in, cov, np.radians(inc), par, f_a=1.0, f_b=1.0)
        
        # Remove areas where the estimate fails (cannot be negative)
        nrcs_MM_r           = np.where(nrcs_MM_r > 0, nrcs_MM_r, np.nan)

        # Replace NRCS with estimated Bragg component
        nrcs                = nrcs_MM_r
        nrcs_f              = nrcs.reshape(n_pix, 2)     
        nrcs_err_mat        = np.full((n_pix, 2), np.nan, dtype=np.float32)  
        # S1 (sat index 0) is not part of nrcs_f for dual-pol; gate validity on it separately below
        s1_valid            = ~np.isnan(nrcs_in[:, :, 0, 1]).reshape(n_pix)
        pol_ind             = 1
        dop                 = dop_in[:, :, :, pol_ind]
        macs                = macs[:,:,:,pol_ind]
        cut_off             = cut_off[:,:,:,pol_ind]
        
        # Estimate the equivalent Bragg contribution in the GMF
        nrcs_lut            = lut['nrcs']
        cov_lut             = lut['cov']
        inc_lut             = nrcs_lut['incidence'].values * np.pi/180
        nrcs_lut_t          = nrcs_lut.transpose(*['w_v','w_u','iwa','incidence','sat','pol'])
        cov_lut_t           = cov_lut.transpose(*['w_v','w_u','iwa','incidence','sat'])
        
        nrcs_MM_r_lut, _, _ = pol_decomposition_nrcs(nrcs_lut_t, cov_lut_t, inc_lut, par, f_a=1.0, f_b=1.0)
        
        # Remove areas where the estimate fails
        nrcs_MM_r_lut       = np.where(nrcs_MM_r_lut > 0, nrcs_MM_r_lut, np.nan)
        
        nrcs_lut = xr.Dataset(
            data_vars={
                'nrcs': (('w_v','w_u','iwa','incidence','sat'), nrcs_MM_r_lut)
            },
            coords={
                'w_v': nrcs_lut['w_v'].values,
                'w_u': nrcs_lut['w_u'].values,
                'iwa': nrcs_lut['iwa'].values,
                'incidence': nrcs_lut['incidence'].values,
                'sat': ['HA','HB']
            }
        )
        
        order       = ['w_v','w_u','incidence','iwa','sat']
        nrcs_lut    = nrcs_lut.transpose(*order)
        
        # Replace NRCS LUT with estimated NRCS Bragg component
        lut         = lut.sel(pol='M').squeeze()
        lut['nrcs'] = nrcs_lut['nrcs']
        
    else:
        raise ValueError(
            "Invalid polarization chosen!"
        )

    if pol != "dual":
        s1_valid = None
        
    # Convert LUTs to numpy and cache by incidence angle to improve speed
    lut_np          = lut_tools.lut_xr2np(lut, par, fill_value=1e3)

    # Flatten inputs
    dop_f           = dop.reshape(n_pix, n_sat)
    macs_f          = macs.reshape(n_pix, n_sat)
    cutoff_f        = cut_off.reshape(n_pix, n_sat)
    dir0_f          = dir0.reshape(n_pix)
    norm0_f         = norm0.reshape(n_pix)
    inc_f           = np.tile(inc, shp_in[0])

    # Precompute
    cos_dir0        = np.cos(dir0_f)
    sin_dir0        = np.sin(dir0_f)
    u0_all          = norm0_f * cos_dir0
    v0_all          = norm0_f * sin_dir0
    valid           = ~np.any(np.isnan(nrcs_f), axis=-1)
    if s1_valid is not None:
        valid       = valid & s1_valid
    valid_idx       = np.where(valid)[0]

    # Incidence angle lookup indices
    inc_lut         = lut_np["incidence"]
    inc_idx         = np.abs(inc_lut[:, None] - inc_f[None, :]).argmin(axis=0)

    # Vectorized observables/variances (avoids recomputation per pixel in the loop below)
    den_f           = np.real(macs_f)
    macs_tv_f       = np.divide(np.imag(macs_f), den_f, out=np.zeros_like(den_f), where=np.abs(den_f) > 1e-12)
    var_nrcs_f      = np.maximum((sigma_nrcs_scl * nrcs_f) ** 2, 1e-12)
    inv_var_nrcs_f  = weight_nrcs**2 / var_nrcs_f
    var_dop         = sigma_dop ** 2
    inv_var_dop     = weight_dop**2 / var_dop
    var_imacs       = sigma_macs**2

    # Full incidence-slice cutoff LUT, cached per incidence index (indep. of coff_ind/iwa)
    cutoff_lut_by_inc = lut_np["cut_off"]

    # Wind grids
    wnd_u_grid      = lut_np["wnd_u_grid"]
    wnd_v_grid      = lut_np["wnd_v_grid"]
    
    # IWA grid
    iwa_grid        = lut_np["iwa"]

    # Loop over all pixels
    for i in tools.progress(0, len(valid_idx), step=1, progress_bar=True):
        pix     = valid_idx[i]

        # Prior
        u0      = u0_all[pix]
        v0      = v0_all[pix]
        u0_err  = wnd_u_grid - u0
        v0_err  = wnd_v_grid - v0
        j1d0    = (u0_err**2 + v0_err**2) / sigma_norm0**2


        # Observables
        nrcs_tv         = nrcs_f[pix]
        dop_tv          = dop_f[pix]
        macs_tv         = macs_tv_f[pix]
        cutoff_tv       = cutoff_f[pix]

        # NRCS variance
        inv_var_nrcs    = inv_var_nrcs_f[pix]

        # cutoff LUT for this pixel's incidence bin, fixed across both "it" iterations below
        cutoff_lut      = cutoff_lut_by_inc[:, :, :, inc_idx[pix], :]

        # Two-step retrieval: create an initial wind and iwa estimate, then iterate again  
        # use the MACS
        coff_ind = 0
        for it in range(2):
            
            # LUT slices
            cache       = lut_np["cache"][(coff_ind, inc_idx[pix])]
            nrcs_lut    = cache["nrcs"]
            dop_lut     = cache["dop"]
            macs_lut    = cache["macs"]

            # NRCS cost
            nrcs_err    = nrcs_lut - nrcs_tv
            j1a         = np.sum(nrcs_err * nrcs_err * inv_var_nrcs, axis=-1)
            
            # MACS cost
            macs_err    = macs_lut - macs_tv
            j1b         = np.sum(macs_err * macs_err * weight_macs**2 / var_imacs, axis=-1)
            
            # Doppler cost
            dop_err     = dop_lut - dop_tv
            j1c         = np.sum(dop_err * dop_err * inv_var_dop, axis=-1)

            # Disable MACS first iteration
            if it == 0:
                j1b[:] = 0.0

            # Total cost
            j1 = j1a + j1b + j1c + j1d0
            v_ind, u_ind = np.unravel_index(np.argmin(j1), j1.shape)

            # Update IWA estimate
            coff_err    = (cutoff_lut[v_ind, u_ind] - cutoff_tv)
            j2          = np.sum(coff_err * coff_err, axis=-1)

            if it == 0:
                coff_ind = np.argmin(j2)
                if np.mean(cutoff_tv) == 0:
                    coff_ind = 0

        # Estimate the wave-Doppler
        wave_dop[pix] = dop_lut[v_ind,u_ind]
        wave_dop[pix][wave_dop[pix] > 100] = np.nan # keeps wave dop from exploding if solution clips into NaN/1e3 region

        # Save outputs and residuals
        wnd_u[pix]          = lut_np["w_u"][u_ind]
        wnd_v[pix]          = lut_np["w_v"][v_ind]
        j1amat[pix]         = j1a[v_ind, u_ind]
        j1bmat[pix]         = j1b[v_ind, u_ind]
        j1cmat[pix]         = j1c[v_ind, u_ind]
        j1d0mat[pix]        = j1d0[v_ind, u_ind]
        u0_err_mat[pix]     = np.squeeze(u0_err)[u_ind] 
        v0_err_mat[pix]     = np.squeeze(v0_err)[v_ind] 
        nrcs_err_mat[pix]   = nrcs_err[v_ind, u_ind]
        dop_err_mat[pix]    = dop_err[v_ind, u_ind]
        macs_err_mat[pix]   = macs_err[v_ind, u_ind]
        coff_err_mat[pix]   = coff_err[coff_ind]
        iwa[pix]            = iwa_grid[coff_ind]
    
    # Reshape final outputs
    wnd_u           = wnd_u.reshape(shp_in[:2])
    wnd_v           = wnd_v.reshape(shp_in[:2])
    wave_dop        = wave_dop.reshape(shp_in[:3])
    j1amat          = j1amat.reshape(shp_in[:2])
    j1bmat          = j1bmat.reshape(shp_in[:2])
    j1cmat          = j1cmat.reshape(shp_in[:2])
    j1d0mat         = j1d0mat.reshape(shp_in[:2])
    u0_err_mat      = u0_err_mat.reshape(shp_in[:2])
    v0_err_mat      = v0_err_mat.reshape(shp_in[:2])
    dop_err_mat     = dop_err_mat.reshape(shp_in[:3])
    macs_err_mat    = macs_err_mat.reshape(shp_in[:3])
    coff_err_mat    = coff_err_mat.reshape(shp_in[:3])
    iwa             = iwa.reshape(shp_in[:2])
    
    if getattr(par,'pol') == 'dual':
        nrcs_err_mat    = nrcs_err_mat.reshape(shp_in[:2]+(2,))
        nrcs_err_mat    = np.stack([np.zeros(shp_in[0:2]), nrcs_err_mat[:,:,0], nrcs_err_mat[:,:,1]], axis=-1)
        u10             = np.sqrt(wnd_u**2+wnd_v**2)
        wnd_dir         = np.arctan2(wnd_v, wnd_u)   # relative to ground range (u), towards +azimuth (v)
        wave_dop_dp     = pol_decomposition_dop(dop_in, nrcs_in, nrcs_MM_r, nrcs_s, nrcs_Mm, iwa, u10,
                                                np.radians(inc), par, wnd_dir=wnd_dir)
        
    else:
        nrcs_err_mat    = nrcs_err_mat.reshape(shp_in[:3])

    l2_out = {
        "wnd_u": wnd_u,
        "wnd_v": wnd_v,
        "wave_dop": wave_dop,
        "j1a": j1amat,
        "j1b": j1bmat,
        "j1c": j1cmat,
        "j1d0": j1d0mat,
        "u0_err": u0_err_mat,
        "v0_err": v0_err_mat,
        "nrcs_err": nrcs_err_mat,
        "dop_err": dop_err_mat,
        "macs_err": macs_err_mat,
        "coff_err": coff_err_mat,
    }
    
    if getattr(par,'pol') == 'dual':       
        l2_out |= {
            "nrcs_MM_r": np.stack([np.zeros(shp_in[0:2]), nrcs_MM_r[:,:,0], nrcs_MM_r[:,:,1]], axis=-1), 
            "nrcs_s": np.stack([np.zeros(shp_in[0:2]), nrcs_s[:,:,0], nrcs_s[:,:,1]], axis=-1), 
            "nrcs_Mm": np.stack([np.zeros(shp_in[0:2]), nrcs_Mm[:,:,0], nrcs_Mm[:,:,1]], axis=-1),
            "wave_dop_dp": np.stack([np.zeros(shp_in[0:2]), wave_dop_dp[:,:,0], wave_dop_dp[:,:,1]], axis=-1),
        }

    return l2_out

def mask_invalid_retrieval(
    w_u, 
    w_v,
    wave_dop, 
    j1a,
    j1b,
    j1d0, 
    threshold_j,
):
    """Set retrievals with excessive observation or prior costs to NaN.

    Parameters
    ----------
    w_u, w_v, wave_dop : numpy.ndarray
        Retrieved wind components and modeled wave Doppler to mask in place.
    j1a, j1b, j1d0 : numpy.ndarray
        NRCS, MACS, and prior cost arrays.
    threshold_j : float
        Maximum allowed cost for retaining a retrieval.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        The masked wind components and wave-Doppler array.

    A pixel is invalidated if any of the supplied costs exceeds the threshold.
    """
        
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
    """Low-pass filter and decimate L1 observables and wind priors.

    Parameters
    ----------
    nrcs, wnd_dir, wnd_norm, imacs, cut_off, incm : numpy.ndarray
        NRCS, prior direction/speed, MACS, cutoff, and incidence arrays.
    rfac : int
        Spatial decimation factor for the current pyramid level.
    cov, dop : numpy.ndarray or None
        Optional covariance and Doppler arrays to filter alongside the other
        observables.

    Returns
    -------
    tuple
        Decimated NRCS, wind direction, wind speed, MACS, incidence, cutoff,
        covariance, and Doppler arrays, in that order.

    The function applies NaN-aware Gaussian filtering and converts the prior
    wind vector to filtered speed and direction before decimation. The Gaussian
    filter has a full width at half maximum of ``rfac`` pixels, the decimated
    pixel size.
    """
    sigma = float(tools.fwhm_to_sigma(rfac))

    tmp = tools.nan_gaussian_filter(nrcs, sigma=sigma, axes=(0,1))
    lr_nrcs = tmp[::rfac, ::rfac, ...]
    
    if np.iscomplexobj(imacs):
        tmp_r = tools.nan_gaussian_filter(np.real(imacs), sigma=sigma, axes=(0,1))
        tmp_i = tools.nan_gaussian_filter(np.imag(imacs), sigma=sigma, axes=(0,1))
        lr_imacs = tmp_r[::rfac, ::rfac, ...] + 1j*tmp_i[::rfac, ::rfac, ...]
    else: 
        tmp = tools.nan_gaussian_filter(imacs, sigma=sigma, axes=(0,1))
        lr_imacs = tmp[::rfac, ::rfac, ...]

    tmp = tools.nan_gaussian_filter(cut_off, sigma=sigma, axes=(0,1))
    lr_cut_off = tmp[::rfac, ::rfac, ...]

    wnd_u = wnd_norm * np.cos(wnd_dir)
    wnd_v = wnd_norm * np.sin(wnd_dir)
    tmp_u = tools.nan_gaussian_filter(wnd_u, sigma=sigma, axes=(0,1))
    tmp_v = tools.nan_gaussian_filter(wnd_v, sigma=sigma, axes=(0,1))
    
    tmp_n = np.sqrt(tmp_u**2+tmp_v**2)
    lr_wnd_norm = tmp_n[::rfac, ::rfac]
    
    tmp_d = np.arctan2(tmp_v,tmp_u)
    lr_wnd_dir = tmp_d[::rfac, ::rfac]
    
    lr_incm = incm[::rfac]
    
    if cov is not None:
        tmp = tools.nan_gaussian_filter(cov, sigma=sigma, axes=(0,1))
        lr_cov = tmp[::rfac, ::rfac]
    else:
        lr_cov = None        
    
    if dop is not None:
        tmp = tools.nan_gaussian_filter(dop, sigma=sigma, axes=(0,1))
        lr_dop = tmp[::rfac, ::rfac]
    else:
        lr_dop = None
        
    return lr_nrcs, lr_wnd_dir, lr_wnd_norm, lr_imacs, lr_incm, lr_cut_off, lr_cov, lr_dop



def retrieve_tsc(l1, wave_dop, obs_geo, par, cov_geo=None):
    """Estimate surface currents from Doppler residuals.

    Parameters
    ----------
    l1 : xarray.Dataset
        L1 Doppler observations with satellite and polarization coordinates.
    wave_dop : numpy.ndarray
        Retrieved wave-only Doppler prediction.
    obs_geo : ObsGeoTrio
        Sentinel-1 and companion observation geometries.
    par : drama.io.cfg.ConfigFile
        Configuration providing radar frequency, polarization, and Doppler
        uncertainty.
    cov_geo : numpy.ndarray, optional
        Optional geometry-error covariance added to the measurement covariance.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Current components in metres per second in the SAR coordinate system.

    The function subtracts wave Doppler from observations and solves the
    geometry-weighted linear system for the two current components.
    """

    # Constants
    f0          = getattr(par,'f0')
    wl          = cnst.c / f0
    sigma_dop   = getattr(par,'sigma_dop')
    pol         = getattr(par,'pol')
    if pol == 'dual':
        pol = 'M'

    # Obs geo
    inc_m       = obs_geo.sentinel1.inc_m
    inc_b_a     = obs_geo.concordia.inc_b
    bist_ang_a  = obs_geo.concordia.bist_ang
    inc_b_b     = obs_geo.discordia.inc_b
    bist_ang_b  = obs_geo.discordia.bist_ang

    # Observation matrix
    A = np.zeros(inc_m.shape + (3, 2))

    # Monostatic
    A[..., 0, 0] = (-2/wl * np.sin(inc_m))

    # Harmony A
    A[..., 1, 0] = (-1/wl * (np.sin(inc_m) + np.sin(inc_b_a) * np.cos(bist_ang_a)))
    A[..., 1, 1] = ( 1/wl * np.sin(inc_b_a) * np.sin(bist_ang_a))

    # Harmony B
    A[..., 2, 0] = (-1/wl * (np.sin(inc_m) + np.sin(inc_b_b) * np.cos(bist_ang_b)))
    A[..., 2, 1] = ( 1/wl * np.sin(inc_b_b) * np.sin(bist_ang_b))

    # Residual Doppler
    d_dop = l1['dop'].sel(pol=pol).values - wave_dop

    # Inversion
    if getattr(par,'pol') == 'dual':
        # Remove the sentinel-1 elements 
        A           = A[...,1:,:]
        d_dop       = d_dop[:,:,1:]
        B           = np.linalg.pinv(A)
        
    elif sigma_dop is not None:
        cov = np.zeros(d_dop.shape + (3,))
        idx = np.arange(3)
        cov[..., idx, idx] = sigma_dop**2

        if cov_geo is not None:
            cov += cov_geo

        W           = np.linalg.inv(cov)
        AtW         = np.einsum("...ji,...jk->...ik", A, W)
        AtWA        = np.einsum("...ij,...jk->...ik", AtW, A)
        AtWA_inv    = np.linalg.inv(AtWA)
        B           = np.einsum("...ij,...jk->...ik", AtWA_inv, AtW)

    else:
        B           = np.linalg.pinv(A)

    # TSC estimate
    tsc = np.einsum("...ij,...j->...i", B, d_dop)

    return tsc[:,:,0], tsc[:,:,1]

def bistatic_pol_coefficients(inc, polgeo, ascending, txpol='V', rxpol='mM'):
    """Linear coefficients of the forward-model bistatic polarimetry.

    Parameters
    ----------
    inc : numpy.ndarray
        S1 (transmitter) incidence angle in radians, any shape.
    polgeo : CompanionPolarizations
        Polarization geometry of the companion.
    ascending : bool
        Orbit direction.
    txpol : str, default='V'
        Transmit polarization.
    rxpol : str, default='mM'
        Receive polarization basis.

    Returns
    -------
    numpy.ndarray
        Shape ``inc.shape + (3, 3)``. Rows: m-channel NRCS, M-channel NRCS and the
        real part of the m-M cross-correlation. Columns: Bragg component (the
        monostatic-equivalent VV Bragg NRCS), scalar component (specular and wave
        breaking) and cross-pol component (wave-breaking and Bragg cross-pol).

    The observables are linear in the three components, so the coefficients are
    obtained by passing unit components through ``polrot.monoeq2bistatic``, the
    function the forward model uses. The decomposition and the wave-Doppler
    estimator are then consistent with the forward model by construction,
    including the Bragg polarization ratio and the HV/VH weighting of the
    cross-pol term. Computed once per unique incidence angle.
    """
    inc = np.asarray(inc, dtype=float)
    inc_u, inverse = np.unique(inc, return_inverse=True)
    coef_u = np.full((inc_u.size, 3, 3), np.nan)
    one, zero = np.ones(1), np.zeros(1)
    units = [(one, zero, zero), (zero, one, zero), (zero, zero, one)]
    for i, theta in enumerate(inc_u):
        if not np.isfinite(theta):
            continue
        for j, (s_r, s_s, s_cp) in enumerate(units):
            c = polrot.monoeq2bistatic(s_r, s_s, s_cp, theta, polgeo, txpol=txpol, rxpol=rxpol,
                                       method='fp', ascending=ascending)[0]
            coef_u[i, :, j] = [c[0, 0].real, c[1, 1].real, c[0, 1].real]
    return coef_u[inverse.reshape(inc.shape)]

def pol_decomposition_nrcs(nrcs, cov, inc, par, rho_a=1.0, rho_b=1.0, f_a=1.0, f_b=1.0):
    """Decompose companion NRCS into Bragg, scalar and cross-polar components.

    Parameters
    ----------
    nrcs : numpy.ndarray
        Observed NRCS on ``(az, grg, sat, pol)``.
    cov : numpy.ndarray
        Cross-correlation between receive channels on ``(az, grg, sat)``.
    inc : numpy.ndarray
        Incidence angle in radians.
    par : drama.io.cfg.ConfigFile
        Settings providing ``mission_config_file``, ``dau`` and ``ascending``.
    rho_a, rho_b : float, default=1.0
        Correlation coefficient of the Bragg term for companions A and B.
    f_a, f_b : float, default=1.0
        Additional scaling of the Bragg polarization ratio for each companion.

    Returns
    -------
    nrcs_MM_r : numpy.ndarray
        Regular (Bragg) component, the monostatic-equivalent VV Bragg NRCS,
        last axis ``(HA, HB)``.
    nrcs_s : numpy.ndarray
        Scalar (non-Bragg) component: specular and wave breaking.
    nrcs_Mm : numpy.ndarray
        Cross-polar component (wave breaking and Bragg), at the level of the
        scattering matrix (sigma_cp in ``polrot.monoeq2bistatic``).

    For each companion a 3x3 linear system relates the components to the two
    NRCS channels and their cross-correlation. Its coefficients come from the
    forward-model polarimetry (``bistatic_pol_coefficients``), so the cross-pol
    component also enters the M channel and the cross-correlation, as it does
    in the forward model; previously it was assumed to appear only in the m
    channel, which pushed it into the scalar component. The system is solved by
    non-negative least squares. Pixels with any negative component are set to
    NaN. ``f`` scales the Bragg m/M polarization ratio and ``rho`` the Bragg m-M
    correlation, relative to the forward model.
    """
    mission_cfg     = getattr(par,'mission_config_file')
    dau             = getattr(par,'dau')
    polgeo_a        = CompanionPolarizations(mission_cfg, -dau/7.4e3)
    polgeo_b        = CompanionPolarizations(mission_cfg, dau/7.4e3)
    ascending       = getattr(par,'ascending')
    txpol           = getattr(par,'txpol','V')
    rxpol           = getattr(par,'rxpolbase','mM')

    # Input NRCS and cross-correlation products
    nrcs_Vm_a       = nrcs[...,1,0]
    nrcs_VM_a       = nrcs[...,1,1]
    nrcs_Vm_b       = nrcs[...,2,0]
    nrcs_VM_b       = nrcs[...,2,1]
    X_a             = cov[...,1]
    X_b             = cov[...,2]

    # Forward-model coefficients: rows (m, M, X), columns (Bragg, scalar, cross-pol)
    A_a             = bistatic_pol_coefficients(inc, polgeo_a, ascending, txpol=txpol, rxpol=rxpol)
    A_b             = bistatic_pol_coefficients(inc, polgeo_b, ascending, txpol=txpol, rxpol=rxpol)

    # Optional changes of the Bragg polarization ratio and m-M correlation
    A_a[...,0,0]    = A_a[...,0,0] * f_a
    A_a[...,2,0]    = A_a[...,2,0] * rho_a * np.sqrt(f_a)
    A_b[...,0,0]    = A_b[...,0,0] * f_b
    A_b[...,2,0]    = A_b[...,2,0] * rho_b * np.sqrt(f_b)

    # Solve
    B_a             = np.stack([nrcs_Vm_a, nrcs_VM_a, X_a], axis=-1)
    x_hat           = _nnls_3x3(A_a, B_a)
    nrcs_MM_r_a     = x_hat[...,0]
    nrcs_s_a        = x_hat[...,1]
    nrcs_Mm_a       = x_hat[...,2]

    B_b             = np.stack([nrcs_Vm_b, nrcs_VM_b, X_b], axis=-1)
    x_hat           = _nnls_3x3(A_b, B_b)
    nrcs_MM_r_b     = x_hat[...,0]
    nrcs_s_b        = x_hat[...,1]
    nrcs_Mm_b       = x_hat[...,2]
    
    # Bragg, scalar and cross-pol components
    nrcs_MM_r       = np.stack([nrcs_MM_r_a, nrcs_MM_r_b], axis=-1)
    nrcs_s          = np.stack([nrcs_s_a, nrcs_s_b], axis=-1)
    nrcs_Mm         = np.stack([nrcs_Mm_a, nrcs_Mm_b], axis=-1)
    
    # Remove invalid results
    valid           = ((nrcs_MM_r >= 0) & (nrcs_s >= 0) & (nrcs_Mm >= 0))
    nrcs_MM_r       = np.where(valid, nrcs_MM_r, np.nan)
    nrcs_s          = np.where(valid, nrcs_s, np.nan)
    nrcs_Mm         = np.where(valid, nrcs_Mm, np.nan)
    
    return nrcs_MM_r, nrcs_s, nrcs_Mm

def iwa_to_fetch(u10, iwa):
    """Invert Elfouhaily's Omega_c(X) relation to recover fetch from inverse wave age."""
    X_0     = 22e3  # dimensionless fetch scalar
    k_0     = g / u10 ** 2
    X       = np.arctanh((iwa / 0.84) ** (-1 / 0.75)) ** (1 / 0.4) * X_0
    return X / k_0

def crosspol_bragg_relations(inc, par):
    """Cross-pol Bragg NRCS ratio and Doppler weight per companion.

    Parameters
    ----------
    inc : numpy.ndarray
        S1 incidence angle in radians, any shape.
    par : drama.io.cfg.ConfigFile
        Settings; ``crosspol_table_file`` names a netCDF file with ``rho_db`` and
        ``alpha`` on ``(sat, incidence)``, for the orbit direction of the scene
        (as for ``dop_lut_file``).

    Returns
    -------
    tuple of numpy.ndarray or None
        ``(rho_a, rho_b, alpha_a, alpha_b)`` with the shape of ``inc``, or None if
        no table is configured. ``rho`` is the cross-pol Bragg NRCS over the
        co-pol (monostatic-equivalent VV) Bragg NRCS, linear. ``alpha`` gives the
        cross-pol Bragg Doppler from the co-pol ones,
        v_x = v_vv + alpha (v_hh - v_vv); in DopRIM the three Bragg Dopplers
        differ only through their tilt MTFs, so
        alpha = (Mt_x - Mt_vv) / (Mt_hh - Mt_vv).

    Both are properties of the Bragg scattering model and depend almost only on
    the incidence angle. Outside the tabulated range the end values are held.
    """
    table_file = getattr(par, 'crosspol_table_file', None)
    if table_file in (None, 'None', ''):
        return None
    with xr.open_dataset(table_file) as tab:
        x = tab['incidence'].values
        rho = [10 ** (np.interp(inc, x, tab['rho_db'].sel(sat=s).values) / 10) for s in ('HA', 'HB')]
        alpha = [np.interp(inc, x, tab['alpha'].sel(sat=s).values) for s in ('HA', 'HB')]
    return rho[0], rho[1], alpha[0], alpha[1]

def pol_decomposition_dop(dop, nrcs, nrcs_MM_r, nrcs_s, nrcs_Mm, iwa, u10, inc, par, wnd_dir=None):
    """Estimate the wave Doppler from the two companion receive polarizations.

    Parameters
    ----------
    dop : numpy.ndarray
        Observed Doppler on ``(az, grg, sat, pol)``.
    nrcs : numpy.ndarray
        Observed NRCS on ``(az, grg, sat, pol)``.
    nrcs_MM_r : numpy.ndarray
        Bragg NRCS component per companion (monostatic-equivalent VV Bragg),
        last axis ``(HA, HB)``.
    nrcs_s : numpy.ndarray
        Scalar (non-Bragg) NRCS component per companion.
    nrcs_Mm : numpy.ndarray
        Cross-polar NRCS component per companion.
    iwa : numpy.ndarray
        Inverse wave age.
    u10 : numpy.ndarray
        Wind speed in metres per second.
    inc : numpy.ndarray
        Incidence angle in radians.
    par : drama.io.cfg.ConfigFile
        Settings providing ``mission_config_file``, ``dau``, ``ascending``,
        ``dop_lut_file`` and ``crosspol_table_file``.
    wnd_dir : numpy.ndarray, optional
        Wind direction in radians: direction the wind blows towards, relative
        to the ground-range direction away from the radar, positive towards
        +azimuth (``arctan2(wnd_v, wnd_u)`` in the radar frame). Used when the
        Doppler LUT has a ``wind_dir`` dimension; without it such a LUT is
        averaged over wind direction.

    Returns
    -------
    numpy.ndarray
        Wave Doppler for each companion, last axis ``(HA, HB)``.

    Each channel's Doppler is the sum of the Dopplers of its scattering terms,
    weighted by their fractions of the channel NRCS. Relative to the VV Bragg
    Doppler D, the terms move with:
      - co-pol Bragg: k_r * D in the m channel, D in the M channel;
      - wave breaking, co- and cross-pol: k_s * D (in DopRIM the cross-pol
        breaking Doppler equals the co-pol one);
      - cross-pol Bragg: k_x * D, with k_x = 1 + alpha * (k_r - 1).
    The NRCS decomposition returns the cross-pol component as one term, because
    its Bragg and breaking parts enter the channels with the same coefficients.
    Its Bragg part is taken as rho * nrcs_MM_r, from the co-pol Bragg
    component, and the remainder as breaking (``crosspol_bragg_relations``).
    Without ``crosspol_table_file`` the whole cross-pol component is treated as
    breaking, as in the earlier estimator. The wave Doppler is the M-channel
    Doppler, obtained from the measured m - M Doppler difference.
    k_r and k_s are interpolated linearly in the Doppler LUT; its empty bins
    are first filled with the nearest filled bin (``fill_lut_gaps``). Fetch is
    derived from the inverse wave age, and LUT coordinates are clipped to its
    range.
    """
    # Estimate the wave-Doppler using both pol channels

    mission_cfg     = getattr(par,'mission_config_file')
    dau             = getattr(par,'dau')
    polgeo_a        = CompanionPolarizations(mission_cfg, -dau/7.4e3)
    polgeo_b        = CompanionPolarizations(mission_cfg, dau/7.4e3)
    ascending       = getattr(par,'ascending')
    txpol           = getattr(par,'txpol','V')
    rxpol           = getattr(par,'rxpolbase','mM')

    # Forward-model coefficients: rows (m, M, X), columns (Bragg, scalar, cross-pol)
    coef_a          = bistatic_pol_coefficients(inc, polgeo_a, ascending, txpol=txpol, rxpol=rxpol)
    coef_b          = bistatic_pol_coefficients(inc, polgeo_b, ascending, txpol=txpol, rxpol=rxpol)
    sigma           = tools.fwhm_to_sigma(getattr(par,'dual_pol_filter_fwhm',2))
        
    # Filter NRCS inputs for the wave-Doppler estimation
    nrcs_Vm_a       = nrcs[...,1,0]
    nrcs_Vm_b       = nrcs[...,2,0]
    nrcs_VM_a       = nrcs[...,1,1]
    nrcs_VM_b       = nrcs[...,2,1]
    nrcs_Mm_a       = tools.nan_gaussian_filter(nrcs_Mm[...,0], sigma=sigma)
    nrcs_Mm_b       = tools.nan_gaussian_filter(nrcs_Mm[...,1], sigma=sigma)
    nrcs_s_a        = tools.nan_gaussian_filter(nrcs_s[...,0],  sigma=sigma)
    nrcs_s_b        = tools.nan_gaussian_filter(nrcs_s[...,1],  sigma=sigma)
    nrcs_r_a        = tools.nan_gaussian_filter(nrcs_MM_r[...,0], sigma=sigma)
    nrcs_r_b        = tools.nan_gaussian_filter(nrcs_MM_r[...,1], sigma=sigma)

    # Doppler difference between receive polarizations
    d_dop_a         = tools.nan_gaussian_filter(dop[:,:,1,0], sigma=sigma) - tools.nan_gaussian_filter(dop[:,:,1,1], sigma=sigma)
    d_dop_b         = tools.nan_gaussian_filter(dop[:,:,2,0], sigma=sigma) - tools.nan_gaussian_filter(dop[:,:,2,1], sigma=sigma)

    # Split the cross-pol component into its Bragg part (x), tied to the co-pol Bragg
    # component, and its wave-breaking part (the remainder)
    xpol            = crosspol_bragg_relations(inc, par)
    if xpol is None:
        print('pol_decomposition_dop: no crosspol_table_file; '
              'treating the whole cross-pol component as wave breaking')
        rho_a, rho_b, alpha_a, alpha_b = 0.0, 0.0, 0.0, 0.0
    else:
        rho_a, rho_b, alpha_a, alpha_b = xpol
    nrcs_x_a        = np.minimum(rho_a * nrcs_r_a, nrcs_Mm_a)
    nrcs_x_b        = np.minimum(rho_b * nrcs_r_b, nrcs_Mm_b)
    nrcs_bc_a       = nrcs_Mm_a - nrcs_x_a
    nrcs_bc_b       = nrcs_Mm_b - nrcs_x_b

    # Fractions of the m and M channels moving with the breaking Doppler (b: scalar
    # component and cross-pol breaking) and with the cross-pol Bragg Doppler (x)
    fb_m_a          = (coef_a[...,0,1] * nrcs_s_a + coef_a[...,0,2] * nrcs_bc_a) / nrcs_Vm_a
    fx_m_a          = coef_a[...,0,2] * nrcs_x_a / nrcs_Vm_a
    fb_M_a          = (coef_a[...,1,1] * nrcs_s_a + coef_a[...,1,2] * nrcs_bc_a) / nrcs_VM_a
    fx_M_a          = coef_a[...,1,2] * nrcs_x_a / nrcs_VM_a
    fb_m_b          = (coef_b[...,0,1] * nrcs_s_b + coef_b[...,0,2] * nrcs_bc_b) / nrcs_Vm_b
    fx_m_b          = coef_b[...,0,2] * nrcs_x_b / nrcs_Vm_b
    fb_M_b          = (coef_b[...,1,1] * nrcs_s_b + coef_b[...,1,2] * nrcs_bc_b) / nrcs_VM_b
    fx_M_b          = coef_b[...,1,2] * nrcs_x_b / nrcs_VM_b

    # Estimate fetch from IWA
    fetch           = iwa_to_fetch(u10, iwa)

    # Pointwise LUT lookup: inc/fetch are broadcast onto a shared 'point' dim so
    # xarray does not build an outer-product grid between the two coordinates
    inc_b, fetch_b, u10_b, dir_b = np.broadcast_arrays(inc, fetch, u10, 0.0 if wnd_dir is None else wnd_dir)

    # Doppler ratios, with the empty LUT bins filled from their nearest filled neighbour
    dop_lut         = fill_lut_gaps(xr.open_dataset(getattr(par,'dop_lut_file')))

    # interp() returns NaN for query points outside the LUT coordinate range;
    # clip to the LUT bounds so out-of-range/invalid fetch estimates don't propagate NaNs
    inc_clip        = np.clip(inc_b, dop_lut['incidence'].values.min(), dop_lut['incidence'].values.max())
    fetch_clip      = np.clip(np.nan_to_num(fetch_b, nan=0.0, posinf=dop_lut['fetch'].values.max(), neginf=0.0), dop_lut['fetch'].values.min(), dop_lut['fetch'].values.max())
    lut_coords      = dict(incidence=xr.DataArray(inc_clip.ravel(), dims='point'),
                           fetch=xr.DataArray(fetch_clip.ravel(), dims='point'))
    if 'wind_speed' in dop_lut.dims:
        u10_clip    = np.clip(u10_b, dop_lut['wind_speed'].values.min(), dop_lut['wind_speed'].values.max())
        lut_coords['wind_speed'] = xr.DataArray(u10_clip.ravel(), dims='point')
    if 'wind_dir' in dop_lut.dims:
        if wnd_dir is None:
            print('pol_decomposition_dop: no wind direction given; using the Doppler LUT averaged over wind direction')
            dop_lut = dop_lut.median('wind_dir')
        else:
            # Wind direction in degrees, wrapped into one period starting at the first bin centre;
            # the LUT is padded periodically so linear interpolation works across 0/360 deg
            dir0 = float(dop_lut['wind_dir'].values[0])
            dir_deg = (np.degrees(dir_b) - dir0) % 360.0 + dir0
            dop_lut = _pad_periodic(dop_lut, 'wind_dir', 360.0)
            lut_coords['wind_dir'] = xr.DataArray(dir_deg.ravel(), dims='point')

    def lookup(name):
        # Linear interpolation of a LUT variable over the coordinates it depends on.
        # A nearest-bin lookup makes k jump at bin edges, which shows up as sharp-edged
        # patches in the wave Doppler; the gaps are filled, so linear does not propagate NaNs.
        var = dop_lut[name]
        k = var.interp(**{d: c for d, c in lut_coords.items() if d in var.dims}, method='linear')
        return k.sel(sat='HA').values.reshape(inc_b.shape), k.sel(sat='HB').values.reshape(inc_b.shape)

    k_r_a, k_r_b    = lookup('k_r_median')
    k_s_a, k_s_b    = lookup('k_s_median')

    # Cross-pol Bragg Doppler ratio, from the co-pol Bragg ratio
    k_x_a           = 1 + alpha_a * (k_r_a - 1)
    k_x_b           = 1 + alpha_b * (k_r_b - 1)

    # Wave-Dop estimation
    wave_dop_a      = _wave_dop_from_fractions(d_dop_a, fb_m_a, fx_m_a, fb_M_a, fx_M_a, k_r_a, k_s_a, k_x_a)
    wave_dop_b      = _wave_dop_from_fractions(d_dop_b, fb_m_b, fx_m_b, fb_M_b, fx_M_b, k_r_b, k_s_b, k_x_b)
    wave_dop        = np.stack([wave_dop_a, wave_dop_b], axis=-1)

    return wave_dop

def _wave_dop_from_fractions(d_dop, fb_m, fx_m, fb_M, fx_M, k_r, k_s, k_x):
    """M-channel Doppler from the m - M Doppler difference.

    fb is the fraction of a channel's NRCS from wave breaking (scalar component
    and cross-pol breaking), fx the fraction from cross-pol Bragg; the rest is
    co-pol Bragg. With D the VV Bragg Doppler, the channel Dopplers are
        f_m = D [ (1 - fb_m - fx_m) k_r + fb_m k_s + fx_m k_x ]
        f_M = D [ 1 + fb_M (k_s - 1) + fx_M (k_x - 1) ]
    The wave Doppler is f_M, obtained by scaling the measured difference
    d_dop = f_m - f_M with (f_M / D) / ((f_m - f_M) / D).
    """
    numerator   = 1 + fb_M * (k_s - 1) + fx_M * (k_x - 1)
    denominator = (k_r * (1 - fb_m - fx_m) + fb_m * k_s + fx_m * k_x
                   - 1 - fb_M * (k_s - 1) - fx_M * (k_x - 1))
    return numerator / denominator * d_dop

def fill_lut_gaps(lut, variables=('k_r_median', 'k_s_median'),
                  dims=('fetch', 'incidence', 'wind_speed', 'wind_dir'), periods=None):
    """Fill empty bins of the Doppler-ratio LUT with the nearest filled bin.

    Parameters
    ----------
    lut : xarray.Dataset
        Doppler-ratio LUT.
    variables : tuple of str
        Variables to fill; missing ones are skipped.
    dims : tuple of str
        Dimensions to fill along, in this order. A bin still empty after a pass
        (no filled bin along that dimension) is filled in a later pass.
    periods : dict, optional
        Period of periodic dimensions, for which the nearest bin is found across
        the wrap-around. Defaults to ``{'wind_dir': 360.0}``.

    Returns
    -------
    xarray.Dataset
        Copy of the LUT with the empty bins filled.

    Bins without samples (NaN) would otherwise return NaN for every pixel that
    maps to them, e.g. long fetch for mature seas or the swath edges.
    """
    periods = {'wind_dir': 360.0} if periods is None else periods
    lut = lut.copy()
    for name in variables:
        if name not in lut:
            continue
        var = lut[name].load()
        for dim in dims:
            if dim in var.dims and np.isnan(var.values).any():
                var = _fill_nearest_along(var, dim, period=periods.get(dim))
        lut[name] = var
    return lut

def _fill_nearest_along(var, dim, period=None):
    """Fill NaNs along one dimension with the nearest non-NaN value (by coordinate).

    For a periodic dimension (``period`` given) the distance wraps around.
    """
    axis = var.get_axis_num(dim)
    values = np.moveaxis(var.values, axis, -1).copy()
    rows = values.reshape(-1, values.shape[-1])
    coord = np.asarray(var[dim].values, dtype=float)
    for row in rows:
        valid = np.isfinite(row)
        if valid.any() and not valid.all():
            idx = np.flatnonzero(valid)
            dist = np.abs(coord[:, None] - coord[idx][None, :])
            if period is not None:
                dist = np.minimum(dist, period - dist)
            nearest = idx[np.argmin(dist, axis=1)]
            row[~valid] = row[nearest[~valid]]
    return var.copy(data=np.moveaxis(rows.reshape(values.shape), -1, axis))

def _pad_periodic(ds, dim, period):
    """Extend a periodic dimension by one wrapped bin on each side (for interpolation)."""
    coord = ds[dim].values
    low = ds.isel({dim: [-1]}).assign_coords({dim: [coord[-1] - period]})
    high = ds.isel({dim: [0]}).assign_coords({dim: [coord[0] + period]})
    return xr.concat([low, ds, high], dim=dim, data_vars='minimal', coords='minimal', compat='override')

def estimate_tsc_gradients(tsc, latitude, par=None, dx=1e3, dy=1e3, weight=(1,2), f_type='tv'):
    
    if par is not None:
        dx      = getattr(par,'l1_resolution')
        dy      = getattr(par,'l1_resolution')
        weight  = getattr(par,'sigma_tsc_grad')
        f_type  = getattr(par,'filt_tsc_grad')

    
    # Note: u is aligned with ground range (x) and v is aligned with az (y).
    # See read_scene()
    if f_type == 'gaussian':
        dtscu_du, dtscu_dv = tools.nan_gradient_filter(tsc[...,0], sigma=weight[0], dx=dx, dy=dy, keep_nans=False)
        dtscv_du, dtscv_dv = tools.nan_gradient_filter(tsc[...,1], sigma=weight[1], dx=dx, dy=dy, keep_nans=False)
    elif f_type == 'tv':
        dtscu_du, dtscu_dv = tools.nan_tv_gradient(tsc[...,0], weight=weight[0], dx=dx, dy=dy, keep_nans=False)
        dtscv_du, dtscv_dv = tools.nan_tv_gradient(tsc[...,1], weight=weight[1], dx=dx, dy=dy, keep_nans=False)
    else:
        raise(ValueError('Invalid filter type selected'))
        
    vorticity   = dtscv_du - dtscu_dv
    divergence  = dtscu_du + dtscv_dv
    
    # The nan filter will create estimates inside the coastline; mask them out
    mask                = ~np.isfinite(tsc[...,0])
    vorticity[mask]     = np.nan
    divergence[mask]    = np.nan
    
    # Coriolis frequency 
    f_cor       = 2*7.2921e-5*np.sin(latitude*np.pi/180)
    vorticity   = vorticity/f_cor
    divergence  = divergence/f_cor
    
    return vorticity, divergence

def _nnls_3x3(matrix, values):
    """Solve independent 3-by-3 least-squares systems with x >= 1e-4.
    This thing prevents the NRCS decomposition from coming up with negative solutions
    """
    minimum = 1e-4 #-40 dB
    matrix = np.asarray(matrix)
    values = np.asarray(values)
    original_shape = np.broadcast_shapes(matrix.shape[:-2], values.shape[:-1])
    matrix = np.broadcast_to(matrix, original_shape + (3, 3)).reshape(-1, 3, 3)
    values = np.broadcast_to(values, original_shape + (3,)).reshape(-1, 3)
    minimum_solution = np.full_like(values, minimum, dtype=np.result_type(matrix, values, float))
    shifted_values = values - np.einsum('nij,nj->ni', matrix, minimum_solution)
    solution = np.zeros_like(values, dtype=np.result_type(matrix, values, float))
    best_residual = np.full(values.shape[0], np.inf, dtype=solution.dtype)

    for active in ((), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)):
        candidate = np.zeros_like(solution)
        if active:
            columns = np.array(active)
            active_matrix = matrix[:, :, columns]
            gram = np.einsum('nki,nkj->nij', active_matrix, active_matrix)
            rhs = np.einsum('nki,nk->ni', active_matrix, shifted_values)
            if len(active) == 1:
                active_solution = rhs / gram[:, 0, 0, None]
            else:
                active_solution = np.linalg.solve(gram, rhs[..., None])[..., 0]
            feasible = np.all(active_solution >= 0, axis=1)
            candidate[:, columns] = np.maximum(active_solution, 0.0)
        else:
            feasible = np.ones(values.shape[0], dtype=bool)

        candidate += minimum_solution
        residual = np.sum((np.einsum('nij,nj->ni', matrix, candidate) - values) ** 2, axis=1)
        update = feasible & (residual < best_residual)
        solution[update] = candidate[update]
        best_residual[update] = residual[update]

    invalid = ~np.isfinite(best_residual)
    solution[invalid] = np.nan
    return solution.reshape(original_shape + (3,))