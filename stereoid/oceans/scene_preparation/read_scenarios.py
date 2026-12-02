__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import numpy.ma as ma
import numpy.typing as npt
import xarray as xr
from matplotlib import pyplot as plt
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator, griddata
import scipy.io as spio
import datetime
import warnings

from drama import constants as cnst
from drama import utils as drtls
from stereoid.oceans.scene_preparation.scene_to_swath import data2swath
import stereoid.oceans.visualization.geo_plot as gplt

warnings.simplefilter(action="ignore", category=RuntimeWarning)

def haversine(
    lon1: npt.ArrayLike, lat1: npt.ArrayLike, lon2: npt.ArrayLike, lat2: npt.ArrayLike
) -> npt.ArrayLike:
    """
    Calculate the great circle distance between two points
    on the earth (specified in decimal degrees)

    Parameters
    ----------
    lon1 : npt.ArrayLike
        Longitude(s) of the first point(s).
    lat1 : npt.ArrayLike
        Latitude(s) of the first point(s).
    lon2 : npt.ArrayLike
        Longitude(s) of the second point(s).
    lat2 : npt.ArrayLike
        Latitude(s) of the second point(s).

    Returns
    -------
    npt.ArrayLike
        The great circle distance(s) between each pair of points in
        the input. The distance(s) are measured in the same units as
        the radius of the Earth.
    """
    lon1, lat1, lon2, lat2 = map(np.deg2rad, [lon1, lat1, lon2, lat2])

    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2

    c = 2 * np.arcsin(np.sqrt(a))
    distance = cnst.r_earth * c
    return distance


def calculate_resampled_locations(
    data_shape: Tuple, smp_in_x: float, smp_in_y: float, smp_out: float
) -> Tuple[npt.NDArray, npt.NDArray]:
    """
    Calculate resampled locations for a given input shape and desired sampling period.

    Parameters
    ----------
    data_shape : Tuple[int, int]
        Shape of the input data as (height, width).
    smp_in_x : float
        Sampling period along the x-axis.
    smp_in_y : float
        Sampling period along the y-axis.
    smp_out : float
        Sampling period of the output.

    Returns
    -------
    Tuple[npt.NDArray, npt.NDArray]
        Arrays containing the resampled x and y locations.

    Notes
    -----
    This function calculates resampled locations based on the input shape and
    sampling periods along the x and y axes. The resampled locations are evenly
    spaced according to the specified output sampling period.
    """
    nxo = int(np.floor(data_shape[1] * smp_in_x / smp_out))
    nyo = int(np.floor(data_shape[0] * smp_in_y / smp_out))
    xo = np.arange(nxo) * smp_out / smp_in_x
    yo = np.arange(nyo) * smp_out / smp_in_y
    return xo, yo


def _resample_model_data(
    observable: npt.NDArray, x_out: npt.NDArray, y_out: npt.NDArray
) -> npt.NDArray:
    """
    Linearly resample the observable using dramas resampling function.
    This is an internal function meant to be used when reading model
    inputs.

    Parameters
    ----------

    observable: npt.NDArray
        The data to resample.
    x_out: npt.NDArray
        The locations along the x-axis on which to resample to.
    y_out: npt.NDArray
        The locations along the y-axis on which to resample to.

    Returns
    -------
    npt.NDArray
        The resampled data.
    """
    return drtls.linresample(
        drtls.linresample(observable, x_out, axis=1, extrapolate=True),
        y_out,
        axis=0,
        extrapolate=True,
    )

def read_scenario_swath(
    scene_file: str, 
    par
    ) -> Tuple[dict, float]:
    """Reads the inputs from a given input scene and swath parameters and returns a dictionary variables in the form
    that the workbench expects. Follows the conventions in 'read_scenario_med'

    Parameters
    ----------
    scene_file : str
        Not used; the path is taken from ``par.scene_file``.
    par : cfg
        input config object

    Returns
    -------
    tuple[Dict[str, npt.NDArray], float]
        A dictionary containing cleaned input variables in the format
        expected by the workbench and the spatial sampling period of
        the output.
    """

    scene_file      = getattr(par,'scene_file')
    track           = int(getattr(par,'orbit_num'))
    mode            = getattr(par,'mode')
    sys_cfg_file    = getattr(par,'mission_config_file')
    l1_resolution   = getattr(par,'l1_resolution')
    ascending       = getattr(par,'ascending')
    time            = datetime.datetime.strptime(getattr(par,'time'),'%Y-%m-%dT%H:%M')
    
    print('Reading scene data from', scene_file)
    data_in         = xr.open_dataset(scene_file)
    if "time" in data_in.dims:
        data_in     = data_in.sel(time=time)
   
    # Cut out swath of the given orbit, resample, and rotate
    scene           = data2swath(sys_cfg_file, data_in, track, grg_smp=l1_resolution, ascending=ascending, mode=mode)
    
    # Currents are not always provided
    if 'tsc_u' not in scene.data_vars:
        Warning('No current data found!')
        scene['tsc_u'] = scene['wnd_u'] * 0.0
        scene['tsc_v'] = scene['wnd_v'] * 0.0
    
    #FIXME: In the future, just return this xarray. For now convert to dictionary to match the other model readers
    wnd_u           = scene['wnd_u'].values
    wnd_v           = scene['wnd_v'].values
    tsc_u           = scene['tsc_u'].values
    tsc_v           = scene['tsc_v'].values
    lat             = scene['lat'].values
    lon             = scene['lon'].values
    rot_angle       = scene['rot_angle'].values

    dic_out = {
        'wnd': np.stack([wnd_u,wnd_v],axis=-1),
        'tsc': np.stack([tsc_u,tsc_v],axis=-1),
        'lon': lon, 
        'lat': lat,
        'az': scene.az.values,
        'grg': scene.grg.values,
        'grid_spacing': l1_resolution,
        'rot_angle': rot_angle}
    
    # Sea surface temperature
    if 'sst' in scene.data_vars:    
        sst = scene['sst'].values
        dic_out |= {'sst': sst}
    
    # Wave model wave breaking probability/fraction
    if 'wave_breaking' in scene.data_vars:
        wave_breaking = scene['wave_breaking'].values
        dic_out |= {'wave_breaking': wave_breaking}
        
    # Water depth
    if 'depth' in scene.data_vars:
        depth = scene['depth'].values
        dic_out |= {'depth': depth}
    
    return dic_out, l1_resolution

def read_scenario_med(ncfile: str, 
                      smp_out = 1000.0,
                      rot_angle = 0.0
                     ) -> Tuple[dict, float]:
    """Read the inputs from Mediteranean CROCO model and return a dictionary variables in the form
    that the workbench expects.

    Parameters
    ----------
    ncfile : string
        File path to Mediteranean NetCDF scene file. 

    smp_out : float
        The desired spatial sampling period of the output.

    rot_angle : float
        Rotation angle in degrees.

    Returns
    -------
    tuple[Dict[str, npt.NDArray], float]
        A dictionary containing cleaned input variables in the format
        expected by the workbench and the spatial sampling period of
        the output.
    """
    data_in = xr.open_dataset(ncfile)
    wnd = np.stack((data_in['uwnd'].values, data_in['vwnd'].values),axis=-1)
    
    lat = data_in['lat'].to_numpy()
    lon = data_in['lon'].to_numpy()

    # Currents are not always provided
    if 'u' in data_in.data_vars:
        tsc = np.stack((data_in['u'].values, data_in['v'].values),axis=-1)
        # tsc = np.stack((data_in['utsc'].isel(time=t).values, data_in['vtsc'].isel(time=t).values),axis=-1)
    else:
        Warning('No current data found!')
        tsc = np.zeros_like(wnd)
    
    # Sea surface temperature
    if 'sst' in data_in.data_vars:    
        sst = data_in['sst'].values
    
    # WW3 wave breaking probability    
    if 'wbt' in data_in.data_vars:
        wave_breaking = data_in['wbt'].values
        
    # Water depth
    if 'depth' in data_in.data_vars:
        depth = data_in['depth'].values
    
    # Spatial sampling
    cos_lat = np.cos(np.radians(lat[0]))

    dx = np.sqrt((np.radians(lon[1] - lon[0]) * cos_lat * cnst.r_earth) ** 2 
               + (np.radians(lat[1] - lat[0]) * cnst.r_earth) ** 2)

    dy = np.sqrt((np.radians(lon[1] - lon[0]) * cos_lat * cnst.r_earth) ** 2 
               + (np.radians(lat[1] - lat[0]) * cnst.r_earth) ** 2)

    # Interpolate and resample
    if smp_out is None:
        smp_out = dx
    else:
        # Resample
        nxo = int(np.floor(wnd.shape[1] * dx / smp_out))
        nyo = int(np.floor(wnd.shape[0] * dy / smp_out))
        xo = np.arange(nxo) * smp_out / dx
        yo = np.arange(nyo) * smp_out / dy

        wnd = drtls.linresample(drtls.linresample(wnd, xo, axis=1, extrapolate=True), yo, axis=0, extrapolate=True)
        tsc = drtls.linresample(drtls.linresample(tsc, xo, axis=1, extrapolate=True), yo, axis=0, extrapolate=True)
        lon = drtls.linresample(lon, xo, extrapolate=True)
        lat = drtls.linresample(lat, yo, extrapolate=True)
        
        if 'sst' in data_in.data_vars:
            sst = drtls.linresample(drtls.linresample(sst, xo, axis=1, extrapolate=True), yo, axis=0, extrapolate=True)
            
        if 'wbt' in data_in.data_vars:
            wave_breaking = drtls.linresample(drtls.linresample(wave_breaking, xo, axis=1, extrapolate=True), yo, axis=0, extrapolate=True)
            
        if 'depth' in data_in.data_vars:
            depth = drtls.linresample(drtls.linresample(depth, xo, axis=1, extrapolate=True), yo, axis=0, extrapolate=True)

    # 2D lat/lon grids
    lon, lat = np.meshgrid(lon, lat)

    # Rotate to align with satellite track    
    if not math.isclose(rot_angle, 0):
        tsc = np.nan_to_num(tsc)
        wnd = np.nan_to_num(wnd)

        wnd = np.stack([ndimage.rotate(wnd[:, :, 0], rot_angle, cval=np.nan),
                        ndimage.rotate(wnd[:, :, 1], rot_angle, cval=np.nan)],axis=-1)
        wnd = ma.masked_invalid(wnd)
        
        tsc = np.stack([ndimage.rotate(tsc[:, :, 0], rot_angle, cval=np.nan),
                        ndimage.rotate(tsc[:, :, 1], rot_angle, cval=np.nan)],axis=-1,)
        tsc = ma.masked_invalid(tsc)
        
        rot_m = np.array([[ np.cos(np.radians(rot_angle)), np.sin(np.radians(rot_angle))],
                          [-np.sin(np.radians(rot_angle)), np.cos(np.radians(rot_angle))]]
                         )
        wnd = np.einsum("lk,ijk->ijl", rot_m, wnd)
        tsc = np.einsum("lk,ijk->ijl", rot_m, tsc)

        if 'sst' in data_in.data_vars:
            sst = np.nan_to_num(sst)
            sst = ndimage.rotate(sst, rot_angle, cval=np.nan)
            sst = ma.masked_invalid(sst)

        if 'wbt' in data_in.data_vars:
            wave_breaking = np.nan_to_num(wave_breaking)
            wave_breaking = ndimage.rotate(wave_breaking, rot_angle, cval=np.nan)
            wave_breaking = ma.masked_invalid(wave_breaking)
            
        if 'depth' in data_in.data_vars:
            depth = np.nan_to_num(depth)
            depth = ndimage.rotate(depth, rot_angle, cval=np.nan)
            # depth = ma.masked_invalid(depth)

        lat = ndimage.rotate(lat, rot_angle, mode="nearest")
        lon = ndimage.rotate(lon, rot_angle, mode="nearest")
        
        # Mask coastlines?
        mask = tsc[:,:,0]**2 + tsc[:,:,1]**2 > 1e-6
        wnd = np.where(mask[:, :, np.newaxis], wnd, np.nan)
        tsc = np.where(mask[:, :, np.newaxis], tsc, np.nan)

    dic_out = {
        'tsc': tsc, 
        'wnd': wnd,
        'lon': lon, 
        'lat': lat,
        'grid_spacing': smp_out,
        'rot_angle': rot_angle*np.ones_like(lon)
    }
    
    if 'sst' in data_in.data_vars:
        dic_out |= {'sst': sst}
        
    if 'wbt' in data_in.data_vars:
        dic_out |= {'wave_breaking': wave_breaking}
        
    if 'depth' in data_in.data_vars:
        dic_out |= {'depth': depth}
    
    return dic_out, smp_out


def read_scenario_xarray(ncfile, smp_out, rot_angle) -> Tuple[dict, float]:
    """Read the inputs from generic model and return a dictionary variables in the form
    that the workbench expects.

    Parameters
    ----------
    ncfile : tuple of Path
        File path to generic scene NetCDF file(s) from an xarray formatted
        dataset with wind and surface current values supplied. 

    smp_out : float
        The desired spatial sampling period of the output.

    rot_angle : float
        Rotation angle in degrees.

    Returns
    -------
    tuple[Dict[str, npt.NDArray], float]
        A dictionary containing cleaned input variables in the format
        expected by the workbench and the spatial sampling period of
        the output.
    """
    data_in = xr.open_dataset(ncfile)

    tsc_v   = data_in['v'].values
    tsc_u   = data_in['u'].values
    wnd_v   = data_in['vwnd'].values
    wnd_u   = data_in['uwnd'].values
    lat     = data_in['lat'].values
    lon     = data_in['lon'].values
    az      = data_in['az'].values
    grg     = data_in['grg'].values
    dx      = az[1]-az[0]
    if 'sst' in data_in:
        sst     = data_in['sst'].values

    dic_out = {
        'tsc_u': tsc_u,
        'tsc_v': tsc_v, 
        'wnd_u': wnd_u,
        'wnd_v': wnd_v,  
        'lon': lon, 
        'lat': lat,
        'az': az,
        'grg': grg, 
        'grid_spacing': dx
    }
    
    return dic_out, dx


def read_scenario_ifremer(
    ncfiles: Tuple[Path, Path, Path],
    smp_out = None,
    rot_angle = 0,
) -> tuple[Dict[str, npt.NDArray], float]:
    """Read the inputs from the Ifremer scene on the west coast of
    France, clean them and return a dictionary variables in the form
    that the workbench expects.

    Parameters
    ----------
    ncfiles : tuple of Path
        File path(s) to the Ifremer scene NetCDF file(s). The first
        entry of the tuple should be the path to the file with the
        outpus of the MARC forecasting system, which contains the
        sea-surface height anomaly. The second entry should be the
        outputs from the AROME model, containing the sea-surface
        temperature. The final entry should be the file containing the
        outputs of WaveWatch III.

    smp_out : float
        The desired spatial sampling period of the output.

    rot_angle : float
        Rotation angle in degrees.

    Returns
    -------
    tuple[Dict[str, npt.NDArray], float]
        A dictionary containing cleaned input variables in the format
        expected by the workbench and the spatial sampling period of
        the output.
    """
    mars_ds, mars_3d_ds, ww3_ds = map(xr.open_dataset, ncfiles)
    # Use the SSHA grid as the reference
    lon, lat = mars_ds.longitude.to_numpy(), mars_ds.latitude.to_numpy()
    time = mars_ds.time.isel(time=0).values
    ssha_da = mars_ds.DELTA_XE.sel(time=time)
    ssha = ssha_da.to_numpy()
    tsc_u_component = mars_ds.U.sel(time=time).to_numpy()
    tsc_v_component = mars_ds.V.sel(time=time).to_numpy()
    # The MARS dataset has the NaN values over cells that correspond
    # to land. Use that as a mask for the WW3 dataset.
    ocean_mask = ~np.isnan(ssha)
    hs = ww3_ds.hs.sel(time=time)
    hs_mask = hs > 0
    lon_ww3 = ww3_ds.longitude.to_numpy()
    lat_ww3 = ww3_ds.latitude.to_numpy()
    # Construct the current vector
    tsc_v = np.zeros(tsc_v_component.shape + (2,))
    tsc_v[..., 0] = tsc_u_component
    tsc_v[..., 1] = tsc_v_component
    # Get the winds from WW3
    wind_u_component = ww3_ds.uwnd.sel(time=time).where(hs_mask).to_numpy()
    wind_v_component = ww3_ds.vwnd.sel(time=time).where(hs_mask).to_numpy()
    # WW3 uses a triangular mesh. Put the winds on the same regular
    # grid as the data from MARS.
    wind_u_component = griddata(
        (lon_ww3, lat_ww3), wind_u_component, (lon, lat), method="linear"
    )
    wind_v_component = griddata(
        (lon_ww3, lat_ww3), wind_v_component, (lon, lat), method="linear"
    )
    # Construct the wind vector
    wind_v = np.zeros_like(tsc_v)
    wind_v[..., 0] = np.where(ocean_mask, wind_u_component, np.nan)
    wind_v[..., 1] = np.where(ocean_mask, wind_v_component, np.nan)
    hs = ww3_ds.hs.sel(time=time).where(hs_mask).to_numpy()
    hs = griddata((lon_ww3, lat_ww3), hs, (lon, lat), method="linear")
    # Get the SST from MARS-3D.
    sst = mars_3d_ds.TEMP.sel(time=time, level=0, method="nearest").to_numpy()
    # MARS-3D is on 2.5 km grid. Interploate the SST to the MARS-2D grid.
    # Dims of SST are (lat, lon). Transpose to have the same order as
    # the other variables.
    sst_interpolator = RegularGridInterpolator(
        (
            mars_3d_ds.longitude.isel(nj=0).to_numpy(),
            mars_3d_ds.latitude.isel(ni=0).to_numpy(),
        ),
        sst.T,
    )
    sst = sst_interpolator((lon, lat))
    # From this point on, all inputs are on the MARS_2D grid.
    # Calculate the azimuth sampling from the lat-lon grid of MARS.
    dx = haversine(lon[0, 0], lat[0, 0], lon[0, 1], lat[0, 1])
    dy = haversine(lon[0, 0], lat[0, 0], lon[1, 0], lat[1, 0])
    if smp_out is None:
        smp_out = dx
    else:
        data_to_resample = (wind_v, hs, tsc_v, sst, ssha, lon, lat)
        xo, yo = calculate_resampled_locations(tsc_v.shape, dx, dy, smp_out)
        # Resample.
        wind_v, hs, tsc_v, sst, ssha, lon, lat = map(
            lambda data: _resample_model_data(data, xo, yo),
            data_to_resample,
        )

    if not math.isclose(rot_angle, 0):
        tsc_v = np.nan_to_num(tsc_v)
        hs = np.nan_to_num(hs)
        wind_v = np.nan_to_num(wind_v)
        sst = np.nan_to_num(sst)
        ssha = np.nan_to_num(ssha)
        wind_v = np.stack(
            [
                ndimage.rotate(wind_v[:, :, 0], rot_angle, cval=np.nan),
                ndimage.rotate(wind_v[:, :, 1], rot_angle, cval=np.nan),
            ],
            axis=-1,
        )
        wind_v = ma.masked_invalid(wind_v)
        tsc_v = np.stack([ndimage.rotate(tsc_v[:, :, 0], rot_angle, cval=np.nan),
                          ndimage.rotate(tsc_v[:, :, 1], rot_angle, cval=np.nan)],axis=-1)
        tsc_v = ma.masked_invalid(tsc_v)
        rot_m = np.array([[np.cos(np.radians(rot_angle)), np.sin(np.radians(rot_angle))],
                          [-np.sin(np.radians(rot_angle)), np.cos(np.radians(rot_angle))]])
        wind_v = np.einsum("lk,ijk->ijl", rot_m, wind_v)
        tsc_v = np.einsum("lk,ijk->ijl", rot_m, tsc_v)
        sst = ndimage.rotate(sst, rot_angle, cval=np.nan)
        sst = ma.masked_invalid(sst)
        ssha = ndimage.rotate(ssha, rot_angle, cval=np.nan)
        ssha = ma.masked_invalid(ssha)
        hs = ndimage.rotate(hs, rot_angle, cval=np.nan)
        hs = ma.masked_invalid(hs)
        lat = ndimage.rotate(lat, rot_angle, mode="nearest")
        lon = ndimage.rotate(lon, rot_angle, mode="nearest")
        
    dic_out = {
        "tsc": tsc_v,
        "wnd": wind_v,
        "sst": sst,
        "ssha": ssha,
        "hs": hs,
        "lon": lon,
        "lat": lat,
        "grid_spacing": smp_out,
    }
    return dic_out, smp_out


def dummy_wind_adjustment(u_in, v_in):
    return 0.95 * u_in, 0.95 * v_in

def read_scenario_California(matfile: str, smp_out = 1e3, rot_angle = 0):
    """Read wind, surface-current, and ancillary fields from a California MAT file.

    Parameters
    ----------
    matfile : str
        Path to the input MATLAB scene file.
    smp_out : float, default=1000
        Output grid spacing in metres; ``None`` retains the native spacing.
    rot_angle : float, default=0
        Counter-clockwise scene rotation angle in degrees.

    Returns
    -------
    tuple[dict, float]
        A dictionary of wind, current, SST, longitude, and latitude arrays,
        plus the output grid spacing in metres.

    The reader converts wind stress to wind speed, resamples the source fields,
    and rotates the scene and vector components when requested.
    """
    scn = spio.loadmat(matfile)
    # crop data to get same dimension for both u and v
    scn['u'] = scn['u'][:, 0:-1]
    scn['su'] = scn['su'][:, 0:-1]
    scn['oclon_u'] = scn['oclon_u'][:, 0:-1]
    scn['oclat_u'] = scn['oclat_u'][:, 0:-1]

    scn['v'] = scn['v'][0:-1, :]
    scn['sv'] = scn['sv'][0:-1, :]

    tsc_v = np.zeros(scn['u'].shape + (2,))
    wind_v = np.zeros_like(tsc_v)

    tsc_v[:, :, 0] = scn['u']
    tsc_v[:, :, 1] = scn['v']

    # convert wind stress to wind speed with Cd=1e-3, air_density = 1.22 kg/m^3
    ind = scn['su'] < 0
    scn['su'][ind] = -scn['su'][ind]
    wind_v[:, :, 0] = np.sqrt(scn['su'] / 1.22e-3)
    wind_v[:, :, 0][ind] = -wind_v[:, :, 0][ind]
    ind = scn['sv'] < 0
    scn['sv'][ind] = -scn['sv'][ind]
    wind_v[:, :, 1] = np.sqrt(scn['sv'] / 1.22e-3)
    wind_v[:, :, 1][ind] = -wind_v[:, :, 1][ind]
    cos_lat = np.cos(np.radians(scn['oclat_u'][0, 0]))
    dx = np.sqrt((np.radians(scn['oclon_u'][0, 1] - scn['oclon_u'][0, 0]) * cos_lat * cnst.r_earth) ** 2
                 + (np.radians(scn['oclat_u'][0, 1] - scn['oclat_u'][0, 0]) * cnst.r_earth) ** 2)
    dy = np.sqrt((np.radians(scn['oclon_u'][1, 0] - scn['oclon_u'][0, 0]) * cos_lat * cnst.r_earth) ** 2 + (
                np.radians(scn['oclat_u'][1, 0] - scn['oclat_u'][0, 0]) * cnst.r_earth) ** 2)
    # print(dx)
    # print(dy)
    lon = scn['oclon_u']
    lat = scn['oclat_u']
    sst = scn['sst']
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
        sst = drtls.linresample(drtls.linresample(sst, xo, axis=1, extrapolate=True),
                                yo, axis=0, extrapolate=True)
        lon = drtls.linresample(drtls.linresample(lon, xo, axis=1, extrapolate=True),
                                yo, axis=0, extrapolate=True)
        lat = drtls.linresample(drtls.linresample(lat, xo, axis=1, extrapolate=True),
                                yo, axis=0, extrapolate=True)
    wind_v = np.transpose(wind_v, axes=[1, 0, 2])
    tsc_v = np.transpose(tsc_v, axes=[1, 0, 2])
    sst = np.transpose(sst)
    lat = np.transpose(lat)
    lon = np.transpose(lon)
    if rot_angle != 0:
        wind_v[np.isnan(wind_v)] = 0
        tsc_v[np.isnan(tsc_v)] = 0
        sst[np.isnan(sst)] = 25
        wind_v = np.stack([ndimage.rotate(wind_v[:, :, 0], rot_angle),
                           ndimage.rotate(wind_v[:, :, 1], rot_angle)], axis=-1)
        tsc_v = np.stack([ndimage.rotate(tsc_v[:, :, 0], rot_angle),
                          ndimage.rotate(tsc_v[:, :, 1], rot_angle)], axis=-1)
        sst = ndimage.rotate(sst, rot_angle)
        lat = ndimage.rotate(lat, rot_angle)
        lon = ndimage.rotate(lon, rot_angle)
        rot_m = np.array([[ np.cos(np.radians(rot_angle)), np.sin(np.radians(rot_angle))],
                          [-np.sin(np.radians(rot_angle)), np.cos(np.radians(rot_angle))]])
        wind_v = np.einsum("lk,ijk->ijl", rot_m, wind_v)
        tsc_v = np.einsum("lk,ijk->ijl", rot_m, tsc_v)

    dic_out = {
        'tsc': tsc_v, 
        'wnd': wind_v, 
        'sst': sst,
        'lon': lon, 
        'lat': lat, 
        'grid_spacing': smp_out,
        'rot_angle': rot_angle*np.ones_like(lon)
    }
    
    return dic_out, smp_out

def read_scenario_DALES_KNMI(
    ncfile,
    smp_out=500,
    wind_adjustment_func=dummy_wind_adjustment,
    SST0=292,
    rot_angle=0,
    add_margin=22e3,
):
    """Read a KNMI DALES large-eddy-simulation wind scene.

    Parameters
    ----------
    ncfile : str or os.PathLike
        NetCDF file with ``U10``, ``V10``, ``w10``, ``latitude`` and
        ``longitude`` on a cross-track grid.
    smp_out : float, default=500
        Target sampling in metres; data are smoothed and decimated to it.
    wind_adjustment_func : callable, default=dummy_wind_adjustment
        Function ``(u, v) -> (u, v)`` applied to the wind components.
    SST0 : float, default=292
        Uniform sea-surface temperature in kelvin.
    rot_angle : float, default=0
        Rotation of the scene in degrees.
    add_margin : float, default=22e3
        Margin in metres padded with the mean wind around the scene.

    Returns
    -------
    dic_out : dict
        Scene with ``tsc`` (zero currents), ``wnd``, ``sst``, ``lon``, ``lat``,
        ``grid_spacing`` and ``rot_angle``.
    smp_out : float
        Actual output sampling in metres.
    """
    swind = xr.open_dataset(ncfile)
    dx = 1e3 * (swind.cross_track.values[1] - swind.cross_track.values[0])
    u = np.flip(np.transpose(swind.U10.values), axis=1)
    v = np.flip(np.transpose(swind.V10.values), axis=1)
    z = np.flip(np.transpose(swind.Wind_height.values), axis=1)
    u, v = wind_adjustment_func(u, v)
    w = np.flip(np.transpose(swind.w10.values), axis=1)
    lat = np.flip(np.transpose(swind.latitude.values), axis=1)
    lon = np.flip(np.transpose(swind.longitude.values), axis=1)
    if int(np.floor(smp_out / dx)) > 1:
        # dec = int(np.floor(smp_out / dx))
        dec = int(np.round(smp_out / dx))
        smp_out = dec * dx
        smp0 = int(dec / 2)
        u = drtls.smooth(u, dec)
        v = drtls.smooth(v, dec)
        w = drtls.smooth(w, dec)
        u = u[smp0:-1:dec, smp0:-1:dec]
        v = v[smp0:-1:dec, smp0:-1:dec]
        w = w[smp0:-1:dec, smp0:-1:dec]
        lat = lat[smp0:-1:dec, smp0:-1:dec]
        lon = lon[smp0:-1:dec, smp0:-1:dec]

    if int(add_margin / smp_out) > 0:
        shp = u.shape
        asmpl = int(add_margin / smp_out)
        shp_out = (shp[0] + 2 * asmpl, shp[1] + 2 * asmpl)
        u_ = np.zeros(shp_out) + np.mean(u)
        u_[asmpl : asmpl + shp[0], asmpl : asmpl + shp[1]] = u
        u = u_
        v_ = np.zeros(shp_out) + np.mean(v)
        v_[asmpl : asmpl + shp[0], asmpl : asmpl + shp[1]] = v
        v = v_

        lat_ = np.arange(shp_out[0]) * (lat[1, 0] - lat[0, 0])
        lat = lat_.reshape((shp_out[0], 1)) + np.zeros_like(u) - lat_[asmpl] + lat[0, 0]
        lon_ = np.arange(shp_out[1]) * (lon[0, 1] - lon[0, 0])
        lon = lon_.reshape((1, shp_out[1])) + np.zeros_like(u) - lon_[asmpl] + lon[0, 0]

    wind_v = np.stack([u, v], axis=-1)
    tsc_v = np.zeros_like(wind_v)
    sst = np.zeros_like(u) + SST0

    if rot_angle != 0:
        wind_v[np.isnan(wind_v)] = 0
        tsc_v[np.isnan(tsc_v)] = 0
        sst[np.isnan(sst)] = 25
        wind_v = np.stack(
            [
                ndimage.rotate(wind_v[:, :, 0], rot_angle),
                ndimage.rotate(wind_v[:, :, 1], rot_angle),
            ],
            axis=-1,
        )
        tsc_v = np.stack(
            [
                ndimage.rotate(tsc_v[:, :, 0], rot_angle),
                ndimage.rotate(tsc_v[:, :, 1], rot_angle),
            ],
            axis=-1,
        )
        sst = ndimage.rotate(sst, rot_angle)
        lat = ndimage.rotate(lat, rot_angle)
        lon = ndimage.rotate(lon, rot_angle)
        rot_m = np.array(
            [
                [np.cos(np.radians(rot_angle)), np.sin(np.radians(rot_angle))],
                [-np.sin(np.radians(rot_angle)), np.cos(np.radians(rot_angle))],
            ]
        )
        wind_v = np.einsum("lk,ijk->ijl", rot_m, wind_v)
        tsc_v = np.einsum("lk,ijk->ijl", rot_m, tsc_v)

    dic_out = {
        "tsc": tsc_v,
        "wnd": wind_v,
        "sst": sst,
        "lon": lon,
        "lat": lat,
        "grid_spacing": smp_out,
        "rot_angle": rot_angle,
    }
    return dic_out, smp_out
    

def read_tsc_wind_from_mat(matfile, smp_out=None):
    """
    Read tsc and wind from mat file (in Claudia Pasquero's format)
    :param matfile:
    :return:
    """
    scn = spio.loadmat(matfile)
    tsc_v = np.zeros(scn["usfc"].shape + (2,))
    wind_v = np.zeros_like(tsc_v)
    tsc_v[:, :, 0] = scn["usfc"]
    tsc_v[:, :, 1] = scn["vsfc"]
    wind_v[:, :, 0] = scn["uwind"]
    wind_v[:, :, 1] = scn["vwind"]
    lat = scn["lat"]
    lon = scn["lon"]
    dx = np.radians(lon[0, 1] - lon[0, 0]) * cnst.r_earth
    dy = np.radians(lat[1, 0] - lat[0, 0]) * cnst.r_earth
    if smp_out is None:
        smp_out = dx
    else:
        # Resample
        xo, yo = calculate_resampled_locations(tsc_v.shape, dx, dy, smp_out)
        wind_v = _resample_model_data(wind_v, xo, yo)
        tsc_v = _resample_model_data(tsc_v, xo, yo)

    return tsc_v, wind_v, smp_out

