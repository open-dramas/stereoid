__author_: "Paco Lopez-Dekker"
__email__:  "f.lopezdekker@tudelft.nl"

import numpy as np
import xarray as xr
from scipy import interpolate
import drama.utils as drtls
from drama.io import cfg
from drama.geo.swath_geo import SingleSwath
from drama.performance.sar import SARModeFromCfg



def data2swath(par_file, data_ocn_wnd, n_track, 
               epoch='2022-04-21T18:00:00', grg_smp=500, ascending=True, az_smp=None, mode="IWS"):
    """Interpolates and rotates ocean and wind data to swath grid. It will fail if the swath does not cover the data area.

    Args:
        par_file (path): path to parameter file 
        data_ocn_wnd (xr.DataSet): scene with ocean and wind data
        n_track: orbit number of the desired swath, in the DRAMA reference, which should be aligned with Sentinel-1 but is not.
        epoch (string, optional): target time as 'YYYY-MM-DDThh:mm:ss'. Defaults to '2022-04-21T00:00:00'.
        grg_smp (float, optional): Groun range sampling. Defaults to 500.
        ascending (bool, optional): Defaults to True.
        az_smp (float, optional): Azimuth sampling, in meter. Defaults to None.
        mode (str, optional): SAR mode to use. Defaults to "IWS".

    Returns:
        xarray.DataSet: Relevant fields interpolated to swath grid with the necessary rotations
    """
    print(f"Generating swath for orbit {n_track}")
    mode = SARModeFromCfg(cfg.ConfigFile(par_file), mode)
    swth = SingleSwath(inc_angle=[mode.incs[0,0],mode.incs[-1,-1]], par_file=par_file, n_current_orbit=n_track, grg_smp=grg_smp, t_smp=1)
    t_ind = np.argmin(np.abs(data_ocn_wnd.time.values - np.datetime64(epoch)))
    if az_smp is None:
        az_smp = swth.grg_smp
    lat_min = data_ocn_wnd.lat.values.min()
    lat_max = data_ocn_wnd.lat.values.max()
    if ascending:
        swth.track_direction = 'ascending'
        ind_min = np.argmin(np.abs(swth.lats[:,0]-lat_min))+1
        ind_max = np.argmin(np.abs(swth.lats[:,-1]-lat_max))
    else:
        swth.track_direction = 'descending'
        ind_min = np.argmin(np.abs(swth.lats[:,-1]-lat_max))+1
        ind_max = np.argmin(np.abs(swth.lats[:,0]-lat_min))
    # print(ind_min)
    # print(ind_max)
    sw_lats = swth.lats[ind_min:ind_max]
    sw_lons = swth.lons[ind_min:ind_max]
    sw_xyz = swth.xyz[ind_min:ind_max]

    daz = np.mean(np.linalg.norm(sw_xyz[1:-1] - sw_xyz[0:-2], axis=-1)) # This is not exact but okay
    nax = int((sw_lats.shape[0]-1) * daz / az_smp)
    azind = np.arange(nax) * az_smp / daz
    # print(azind.max())
    # print(azind.min())
    # print(sw_lats.shape)
    sw_lats = drtls.linresample(sw_lats, azind, axis=0)
    sw_lons = drtls.linresample(sw_lons, azind, axis=0)
    if swth.is_bistatic:
        sw_northing = drtls.linresample(swth.master_northing[ind_min:ind_max], azind, axis=0)
    else:
        sw_northing = drtls.linresample(swth.northing[ind_min:ind_max], azind, axis=0)
    sw_inc = drtls.linresample(swth.master_incident[ind_min:ind_max], azind, axis=0)
    print("Interpolaating and rotating fields")
    # define interpolators on regular grid
    f_u = interpolate.RegularGridInterpolator((data_ocn_wnd.lat.values, data_ocn_wnd.lon.values), data_ocn_wnd.u.values[t_ind,0], bounds_error=False, fill_value=np.nan)
    f_v = interpolate.RegularGridInterpolator((data_ocn_wnd.lat.values, data_ocn_wnd.lon.values), data_ocn_wnd.v.values[t_ind,0], bounds_error=False, fill_value=np.nan)
    f_z = interpolate.RegularGridInterpolator((data_ocn_wnd.lat.values, data_ocn_wnd.lon.values), data_ocn_wnd.zeta.values[t_ind], bounds_error=False, fill_value=np.nan)
    f_wu = interpolate.RegularGridInterpolator((data_ocn_wnd.lat.values, data_ocn_wnd.lon.values), data_ocn_wnd.uwnd.values[t_ind,0], bounds_error=False, fill_value=np.nan)
    f_wv = interpolate.RegularGridInterpolator((data_ocn_wnd.lat.values, data_ocn_wnd.lon.values), data_ocn_wnd.vwnd.values[t_ind,0], bounds_error=False, fill_value=np.nan)

    # prepare target points (flatten)
    pts = np.column_stack((sw_lats.ravel(), sw_lons.ravel()))

    # interpolate
    u_interp = f_u(pts).reshape(sw_lons.shape)
    v_interp = f_v(pts).reshape(sw_lons.shape)
    z_interp = f_z(pts).reshape(sw_lons.shape)
    uw_interp = f_wu(pts).reshape(sw_lons.shape)
    vw_interp = f_wv(pts).reshape(sw_lons.shape)
    # rotate to along-track/cross-track
    rot_m = np.zeros(sw_northing.shape + (2,2))
    rot_angle = sw_northing + np.pi/2
    rot_m[:,:,0,0] =  np.cos(rot_angle)
    rot_m[:,:,0,1] =  -np.sin(rot_angle)
    rot_m[:,:,1,0] = np.sin(rot_angle)
    rot_m[:,:,1,1] =  np.cos(rot_angle)
    tsc = np.einsum("...ij,...j->...i", rot_m, np.stack([u_interp, v_interp], axis=-1))
    wnd = np.einsum("...ij,...j->...i", rot_m, np.stack([uw_interp, vw_interp], axis=-1))
    # tsc = np.einsum("lk,ijk->ijl", rot_m, tsc)
    ds_interp = xr.Dataset(
        data_vars=dict(
            tsc=(["az", "grg", "uv"], tsc),
            wnd=(["az", "grg", "uv"], wnd),
            #v=(["az", "grg"], v_interp),
            z=(["az", "grg"], z_interp),
            northing = (["az", "grg"], sw_northing),
            tx_inc = (["az", "grg"], sw_inc),
        ),
        coords=dict(
            grg=(["grg"], np.arange(sw_lats.shape[1]) * swth.grg_smp),
            az=(["az"], np.arange(tsc.shape[0]) * az_smp),
            lat=(["az", "grg"], sw_lats),
            lon=(["az", "grg"], sw_lons),
            uv=(["uv"], ["along", "cross"])
        ),
        attrs=dict(description="Interpolated fields on target grid"),
    )
    return ds_interp