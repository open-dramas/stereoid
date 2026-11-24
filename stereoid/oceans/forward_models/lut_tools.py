__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

import numpy as np
import xarray as xr
from scipy.interpolate import RegularGridInterpolator
from scipy.interpolate import interp1d

def prepare_lut(lut_in, par):
    """Interpolate a polar wind GMF onto a Cartesian wind-vector grid.

    Parameters
    ----------
    lut_in : xarray.Dataset
        GMF with wind direction, wind speed, incidence, inverse wave age,
        satellite, and polarization coordinates.
    par : drama.io.cfg.ConfigFile
        Inversion configuration supplying Cartesian wind and axis step sizes,
        and the orbit direction of the scene (``ascending``, default True).

    Returns
    -------
    xarray.Dataset
        Interpolated GMF indexed by Cartesian wind components, incidence,
        inverse wave age, satellite, and polarization.

    Each lookup variable is transformed from polar wind coordinates, then the
    transformed data are assembled into one dataset for retrieval. If the
    scene's orbit direction differs from the LUT's (``ascending`` attribute of
    the LUT, assumed ascending if absent), the LUT is converted with
    ``mirror_lut_orbit``.
    """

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

    # A LUT computed for one orbit direction serves the other one through
    # the azimuth mirror symmetry of the formation (see mirror_lut_orbit)
    lut_ascending   = bool(lut_in.attrs.get('ascending', 1))
    ascending       = bool(getattr(par, 'ascending', True))
    if ascending != lut_ascending:
        lut_interp  = mirror_lut_orbit(lut_interp)

    order       = ['w_v','w_u','incidence','iwa','sat','pol']
    lut_interp  = lut_interp.transpose(*order)
    
    return lut_interp

def mirror_lut_orbit(lut):
    """Convert a Cartesian LUT between ascending and descending geometry.

    Parameters
    ----------
    lut : xarray.Dataset
        LUT from ``prepare_lut`` with ``w_u`` (ground range) and ``w_v``
        (azimuth) wind axes and a ``sat`` dimension with 'HA' and 'HB'.

    Returns
    -------
    xarray.Dataset
        LUT for the opposite orbit direction.

    At a given S1 incidence, the companion geometry for one orbit direction is
    the azimuth mirror image of the other, with the companions exchanged:
    HA descending sees from the receiver incidence of HB ascending, with a
    bistatic angle of opposite sign (and vice versa). Mirroring the geometry
    and the wind together leaves the scattering unchanged, so
    ``f_dsc(HA, u, v) = f_asc(HB, u, -v)``. The mirror is exact to within
    ~0.1 deg in the companion geometry. NRCS, Doppler, cutoff and MACS ratio
    are even under the mirror; the m-M cross-correlation ``cov`` is odd
    because the polarization rotation angle changes sign. S1 is monostatic
    and therefore unchanged.
    """
    w_v = lut['w_v'].values
    if not np.allclose(w_v, -w_v[::-1]):
        raise ValueError('Mirroring the LUT requires a w_v grid symmetric about zero')

    # Mirror the azimuth wind component: f(u, v) -> f(u, -v)
    mirrored    = lut.isel(w_v=slice(None, None, -1)).assign_coords(w_v=w_v)

    # Exchange the companions
    sat_order   = lut['sat'].values
    swapped     = [{'HA': 'HB', 'HB': 'HA'}.get(str(s), str(s)) for s in sat_order]
    mirrored    = mirrored.assign_coords(sat=swapped).sel(sat=sat_order)

    # Variables that are odd under the azimuth mirror
    if 'cov' in mirrored:
        mirrored['cov'] = -mirrored['cov']

    # Keep S1 as is (monostatic, so unaffected by the orbit direction)
    companions  = lut['sat'].isin(['HA', 'HB'])
    out         = xr.Dataset({v: xr.where(companions, mirrored[v], lut[v]) for v in lut.data_vars})
    return out.transpose(*lut.dims)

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
    """Transform a polar wind LUT to Cartesian coordinates and resample its axes.

    Parameters
    ----------
    lut_in : numpy.ndarray
        Lookup values whose trailing dimensions are wind direction and speed.
    wind_dir : numpy.ndarray
        Wind-direction grid in degrees.
    wind_speed : numpy.ndarray
        Wind-speed grid in metres per second.
    incidence : numpy.ndarray
        Incidence-angle grid in degrees.
    iwa : numpy.ndarray
        Inverse-wave-age grid.
    uv_step : float, default=0.25
        Cartesian wind-component grid spacing in metres per second.
    inc_step : float, default=0.5
        Output incidence-angle spacing in degrees when refining the grid.
    iwa_step : float, default=0.5
        Output inverse-wave-age spacing when refining the grid.
    method : str, default='linear'
        Interpolation method used for the polar-to-Cartesian transform.
    fill_value : float, default=numpy.nan
        Value assigned outside the source grid.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Resampled lookup values, Cartesian wind-u and wind-v coordinates, and
        the resulting incidence and inverse-wave-age grids.

    The function wraps the periodic direction axis, interpolates each table
    onto Cartesian wind coordinates, and optionally refines incidence and IWA.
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
    """Convert a prepared xarray GMF into cached NumPy lookup arrays.

    Parameters
    ----------
    lut : xarray.Dataset
        Cartesian lookup table with the polarization selected when required.
    par : drama.io.cfg.ConfigFile
        Inversion configuration, including polarization mode.
    fill_value : float, default=1000
        Replacement value for NaNs in lookup arrays.

    Returns
    -------
    dict
        Dictionary of NumPy observable arrays, wind grids, axis coordinates,
        and cached slices for each inverse-wave-age/incidence pair.

    The function removes xarray indexing from the per-pixel retrieval loop.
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
    out['macs']     = np.nan_to_num(lut["macs_ratio"].values.astype(np.float32), nan=fill_value)
    out["dop"]      = np.nan_to_num(lut["dop"].values.astype(np.float32), nan=fill_value)
    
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

def lut_jacobian(lut, variables=('nrcs', 'dop'), incidence=None, iwa=None):
    """Compute the Jacobian of GMF observables w.r.t. the Cartesian wind.

    Parameters
    ----------
    lut : xarray.Dataset
        Cartesian lookup table as returned by `prepare_lut`, with `w_u` and
        `w_v` wind-component coordinates.
    variables : sequence of str, default=('nrcs', 'dop')
        LUT variables to differentiate.
    incidence : float or array_like, optional
        Incidence angle(s) [deg] to select (nearest LUT node). All incidence
        angles are kept if None.
    iwa : float or array_like, optional
        Inverse wave age(s) to select (nearest LUT node). All are kept if None.

    Returns
    -------
    xarray.Dataset
        One variable `jac_<var>` per input variable, holding the partial
        derivatives d<var>/dU_u and d<var>/dU_v stacked along a new
        `wind_component` dimension. Dimensions are ordered as
        (sat, pol, wind_component, ..., w_v, w_u), so that for a fixed
        polarization, incidence and wind each (sat, wind_component) slice is
        the Jacobian matrix J of the multi-dimensional GMF.

    Derivatives are computed with second-order central differences
    (one-sided at the edges of the wind grid) using `xarray.differentiate`.
    """
    sel = {}
    if incidence is not None:
        sel['incidence'] = incidence
    if iwa is not None:
        sel['iwa'] = iwa
    if sel:
        lut = lut.sel(sel, method='nearest')

    wind_component = xr.DataArray(['U_u', 'U_v'], dims='wind_component',
                                  name='wind_component')
    jac = xr.Dataset()
    for var_name in variables:
        d_du = lut[var_name].differentiate('w_u')
        d_dv = lut[var_name].differentiate('w_v')
        jac_var = xr.concat([d_du, d_dv], dim=wind_component)
        lead_dims = [d for d in ('sat', 'pol', 'wind_component') if d in jac_var.dims]
        jac[f'jac_{var_name}'] = jac_var.transpose(*lead_dims, ..., 'w_v', 'w_u')

    return jac
