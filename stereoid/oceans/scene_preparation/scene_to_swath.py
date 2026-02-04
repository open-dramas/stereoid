__author_: "Paco Lopez-Dekker"
__email__:  "f.lopezdekker@tudelft.nl"

import numpy as np
import xarray as xr
from scipy import interpolate
import drama.utils as drtls
from drama.io import cfg
from drama.geo.swath_geo import SingleSwath
from drama.performance.sar import SARModeFromCfg



def data2swath(par_file, 
               data_in, 
               n_track, 
               grg_smp=500, 
               ascending=True, 
               az_smp=None, 
               mode="IWS"):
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
    # t_ind = np.argmin(np.abs(data_ocn_wnd.time.values - np.datetime64(epoch)))
    if az_smp is None:
        az_smp = swth.grg_smp
    lat_min = data_in.lat.values.min()
    lat_max = data_in.lat.values.max()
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
    
    print("Interpolating and rotating fields")
    
    # define the rotation matrix
    # rotate to along-track/cross-track
    rot_m = np.zeros(sw_northing.shape + (2,2))
    rot_angle = sw_northing + np.pi/2
    
    if not ascending:
       rot_angle = rot_angle + np.pi

    rot_m[:,:,0,0] =  np.cos(rot_angle)
    rot_m[:,:,0,1] = -np.sin(rot_angle)
    rot_m[:,:,1,0] =  np.sin(rot_angle)
    rot_m[:,:,1,1] =  np.cos(rot_angle)
    
    # the rotation is (approx) constant in azimuth but varies a little in range. keep this to apply rotation to the wave spectra
    rot_out = rot_angle[0,:]
    
    # prepare target points (flatten)
    pts = np.column_stack((sw_lats.ravel(), sw_lons.ravel()))
    
    # interpolate wind vectors (must be present in dataset)
    f_wu = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['uwnd'].values, bounds_error=False, fill_value=np.nan)
    f_wv = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['vwnd'].values, bounds_error=False, fill_value=np.nan)
    uw_interp = f_wu(pts).reshape(sw_lons.shape)
    vw_interp = f_wv(pts).reshape(sw_lons.shape)
    wnd = np.einsum("...ij,...j->...i", rot_m, np.stack([uw_interp, vw_interp], axis=-1))
    
    scene_out = xr.Dataset(
        data_vars=dict(
            wnd_u=(["az", "grg"], wnd[:,:,0]),
            wnd_v=(["az", "grg"], wnd[:,:,1]),
            northing = (["az", "grg"], sw_northing),
            rot_angle = (["az", "grg"], rot_angle),
        ),
        coords=dict(
            grg = (["grg"], np.arange(sw_lats.shape[1]) * swth.grg_smp),
            az  = (["az"], np.arange(wnd.shape[0]) * az_smp),
            lat = (["az", "grg"], sw_lats),
            lon = (["az", "grg"], sw_lons),
            inc = (["az", "grg"], sw_inc),
        ),
        attrs=dict(description="Interpolated fields on target grid"),
    )
    
    # Now check for other variables present and add them to the dataset
    # if currents in dataset
    if 'u' in data_in.data_vars:
        f_u = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['u'].values, bounds_error=False, fill_value=np.nan)
        f_v = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['v'].values, bounds_error=False, fill_value=np.nan)
        u_interp = f_u(pts).reshape(sw_lons.shape)
        v_interp = f_v(pts).reshape(sw_lons.shape)
        tsc = np.einsum("...ij,...j->...i", rot_m, np.stack([u_interp, v_interp], axis=-1))
        scene_out['tsc_u'] = (('az', 'grg'), tsc[:,:,0])
        scene_out['tsc_v'] = (('az', 'grg'), tsc[:,:,1])
   
    # if sst in dataset
    if 'sst' in data_in.data_vars:
        f_sst = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['sst'].values, bounds_error=False, fill_value=np.nan)
        sst_interp = f_sst(pts).reshape(sw_lons.shape)
        scene_out['sst'] = (('az', 'grg'), sst_interp)

    # if salinity in dataset
    if 'zeta' in data_in.data_vars:
        f_zeta = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['zeta'].values, bounds_error=False, fill_value=np.nan)
        zeta_interp = f_zeta(pts).reshape(sw_lons.shape)
        scene_out['zeta'] = (('az', 'grg'), zeta_interp)
        
    # if wave breaking fraction in dataset
    if 'wbt' in data_in.data_vars:
        f_wbt = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['wbt'].values, bounds_error=False, fill_value=np.nan)
        wbt_interp = f_wbt(pts).reshape(sw_lons.shape)
        scene_out['wave_breaking'] = (('az', 'grg'), wbt_interp)
    
    # if depth in dataset
    if 'depth' in data_in.data_vars:
        f_depth = interpolate.RegularGridInterpolator((data_in['lat'].values, data_in['lon'].values), data_in['depth'].values, bounds_error=False, fill_value=np.nan)
        depth_interp = f_depth(pts).reshape(sw_lons.shape)
        scene_out['depth'] = (('az', 'grg'), depth_interp)
    
    return scene_out

def orbs_from_aqs(aqs_asc, aqs_dsc, longrid):
    asc_orb_lons = {}
    dsc_orb_lons = {}
    for acq, lon in zip(aqs_asc.flatten(), longrid.flatten()):
        for orb in acq.orbnum:
            if not orb in asc_orb_lons.keys():
                asc_orb_lons[orb] = [lon, lon]
            else:
                asc_orb_lons[orb] = [np.min([asc_orb_lons[orb][0], lon]), np.max([asc_orb_lons[orb][1], lon])]
    for acq, lon in zip(aqs_dsc.flatten(), longrid.flatten()):
        for orb in acq.orbnum:
            if not orb in dsc_orb_lons.keys():
                dsc_orb_lons[orb] = [lon, lon]
            else:
                dsc_orb_lons[orb] = [np.min([dsc_orb_lons[orb][0], lon]), np.max([dsc_orb_lons[orb][1], lon])]    
    return  dict(sorted(asc_orb_lons.items())), dict(sorted(dsc_orb_lons.items()))