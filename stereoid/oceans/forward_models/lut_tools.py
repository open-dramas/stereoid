__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import interp1d

def prepare_lut(lut_in, par):

    wind_dir    = lut_in['wind_direction'].values
    wind_speed  = lut_in['wind_norm'].values
    incidence   = lut_in['incidence'].values
    iwa         = lut_in['iwa'].values
    uv_step     = getattr(par,'duv', 0.25)
    inc_step    = getattr(par,'dinc', 0.5)
    iwa_step    = getattr(par,'diwa', 0.05)
    lut_interp  = xr.Dataset()

    input_dims = (
        "sat",
        "pol",
        "iwa",
        "incidence",
        "wind_direction",
        "wind_norm",
    )

    # Make sure everything is in the expected order
    lut_in = lut_in.transpose(*input_dims)

    for var_name in lut_in.data_vars:

        # Convert to numpy 
        var_np = lut_in[var_name].values

        # Polar -> Cartesian transform
        var_crt, wind_u, wind_v, inc_new, iwa_new = lut_pol2cart(
            var_np, 
            wind_dir=wind_dir, 
            wind_speed=wind_speed, 
            incidence=incidence,
            iwa=iwa, 
            uv_step=uv_step, 
            inc_step=inc_step, 
            iwa_step=iwa_step)

        # Build xarray variable
        if var_name == 'cov_r':
            output_dims = (
                "sat",
                "iwa",
                "incidence",
                "w_v",
                "w_u",
            )
            var_name = 'cov'
            var_da = xr.DataArray(
                data = var_crt,
                dims = output_dims,
                coords = {
                    "sat": lut_in['sat'].values,
                    "iwa": iwa_new,
                    "incidence": inc_new,
                    "w_u": wind_u,
                    "w_v": wind_v,
                },
                name = var_name,
            )
        else:
            output_dims = (
                "sat",
                "pol",
                "iwa",
                "incidence",
                "w_v",
                "w_u",
            )
            var_da = xr.DataArray(
            data = var_crt,
            dims = output_dims,
            coords = {
                "sat": lut_in['sat'].values,
                "pol": lut_in['pol'].values,
                "iwa": iwa_new,
                "incidence": inc_new,
                "w_u": wind_u,
                "w_v": wind_v,
            },
            name = var_name,
        )

        lut_interp[var_name] = var_da

    order       = ['w_v','w_u','incidence','iwa','sat','pol']
    lut_interp  = lut_interp.transpose(*order)
    
    return lut_interp

def lut_pol2cart(
    lut_in,
    wind_dir,
    wind_speed,
    incidence,
    iwa,
    uv_step=0.25,
    inc_step=0.5,
    iwa_step=0.5,
    method="linear",
    fill_value=np.nan,
):
    """
    Convert polar LUT to Cartesian, and interpolate along incidence and IWA.

    Parameters
    ----------
    lut_in : ndarray
        Shape (..., n_wdir, n_wspd)

    wind_dir : ndarray
        Wind direction grid [deg]

    wind_speed : ndarray
        Wind speed grid [m/s]
        
    inci

    uv_step : float
        Cartesian grid spacing

    method : str
        Interpolation method

    Returns
    -------
    out : ndarray
        Shape (..., n_v, n_u)

    u : ndarray
    v : ndarray
    """

    # Make Cartesian grid
    umax            = wind_speed.max()
    n               = int(2 * np.ceil(umax / uv_step)) + 1
    u               = np.linspace(-umax, umax, n)
    v               = np.linspace(-umax, umax, n)
    ug, vg          = np.meshgrid(u, v, indexing="xy")

    # Cartesian to polar
    wspd            = np.sqrt(ug**2 + vg**2)
    wdir            = np.degrees(np.arctan2(vg, ug))
    wdir            = np.mod(wdir, 360)

    # Wrap periodic dimension
    wind_dir        = np.asarray(wind_dir)

    # Remove duplicate periodic endpoint if present
    if np.isclose(wind_dir[0], 0) and np.isclose(wind_dir[-1], 360):
        wind_dir    = wind_dir[:-1]
        lut_in      = lut_in[..., :-1, :]

    # Periodic extension
    wind_dir_ext    = np.concatenate([[wind_dir[-1] - 360], wind_dir, [wind_dir[0] + 360]])
    data_ext        = np.concatenate([lut_in[..., -1:, :], lut_in, lut_in[..., :1, :]], axis=-2)

    # Interpolation points
    pts             = np.stack([wdir.ravel(), wspd.ravel()], axis=-1)

    # Flatten leading dims
    leading_shape   = lut_in.shape[:-2]
    data_flat       = data_ext.reshape(-1, data_ext.shape[-2], data_ext.shape[-1])
    lut_out         = np.empty((data_flat.shape[0], v.size, u.size), dtype=lut_in.dtype)

    # Interpolate
    for i in range(data_flat.shape[0]):
        interp = RegularGridInterpolator(
            (wind_dir_ext, wind_speed),
            data_flat[i],
            method=method,
            bounds_error=False,
            fill_value=fill_value,
        )
        lut_out[i] = interp(pts).reshape(v.size, u.size)

    # Restore dimensions
    lut_out = lut_out.reshape(*leading_shape, v.size, u.size)

    # IWA interpolation
    if iwa_step < np.abs(iwa[1]-iwa[0]):
        iwa_new = np.arange(iwa.min(), iwa.max() + iwa_step, iwa_step)

        f = interp1d(
            iwa,
            lut_out,
            axis=-4,          # iwa axis after conversion
            kind="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        lut_out = f(iwa_new)
    else:
        iwa_new = iwa
    
    # Incidence angle interpolation
    if inc_step < np.abs(incidence[1]-incidence[0]):
        inc_new = np.arange(incidence.min(), incidence.max() + inc_step, inc_step)

        f = interp1d(
            incidence,
            lut_out,
            axis=-3,          # incidence axis after conversion
            kind="linear",
            bounds_error=False,
            fill_value=np.nan,
        )
        lut_out = f(inc_new)
    else:
        inc_new = incidence

    return lut_out, u, v, inc_new, iwa_new

def lut_xr2np(lut, par, fill_value=1e3):
    """
    Convert xarray LUT dataset into fast NumPy lookup tables.
    This removes all xarray operations from the retrieval loop.
    A polarization should already be selected.

    Parameters
    ----------
    lut : xr.Dataset
        LUT dataset.

    pol : str
        'M', 'm', or 'dual'

    fill_value : float
        NaN replacement.

    Returns
    -------
    dict
        Dictionary containing NumPy LUT arrays and metadata.
    """

    # ------------------------------------------------------------
    # Coordinate vectors
    # ------------------------------------------------------------

    out                 = {}
    out["w_u"]          = lut.w_u.values.astype(np.float32)
    out["w_v"]          = lut.w_v.values.astype(np.float32)
    out["incidence"]    = lut.incidence.values.astype(np.float32)
    out["iwa"]          = lut.iwa.values.astype(np.float32)

    # ------------------------------------------------------------
    # Precompute wind grids
    # ------------------------------------------------------------

    out["wnd_u_grid"]   = out["w_u"][None, :]
    out["wnd_v_grid"]   = out["w_v"][:, None]

    # ------------------------------------------------------------
    # Convert LUT variables to numpy
    #
    # Expected dims:
    # (w_v, w_u, iwa, incidence, sat)
    # ------------------------------------------------------------


    lut             = lut.transpose("w_v","w_u","iwa","incidence","sat")
    out["nrcs"]     = np.nan_to_num(lut["nrcs"].values.astype(np.float32), nan=fill_value)
    out["cut_off"]  = np.nan_to_num(lut["cut_off"].values.astype(np.float32), nan=fill_value)
    out["dop"]      = np.nan_to_num(lut["dop"].values.astype(np.float32), nan=fill_value)
    out['macs']     = np.nan_to_num(lut["macs_ratio"].values.astype(np.float32), nan=fill_value)
    
    if getattr(par,'pol') == 'dual':
        out["nrcs"]     = np.nan_to_num(lut["nrcs"].isel(sat=slice(1,3)).values.astype(np.float32), nan=fill_value)
    else:
        out["nrcs"]     = np.nan_to_num(lut["nrcs"].values.astype(np.float32), nan=fill_value)

    # ------------------------------------------------------------
    # Cache incidence LUT slices
    # Prevents repeated slicing during retrieval.
    # ------------------------------------------------------------

    out["cache"] = {}

    n_iwa = out["nrcs"].shape[2]
    n_inc = out["nrcs"].shape[3]

    for iwa_ind in range(n_iwa):
        for inc_ind in range(n_inc):
            key = (iwa_ind, inc_ind)

            out["cache"][key] = {
                "nrcs": out["nrcs"][:, :, iwa_ind, inc_ind],
                "macs": out["macs"][:, :, iwa_ind, inc_ind],
                "cut_off": out["cut_off"][:, :, iwa_ind, inc_ind],
                "dop": out["dop"][:, :, iwa_ind, inc_ind],
            }

    return out