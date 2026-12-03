import logging
import os
from typing import Sequence

import numpy as np
import scipy
import xarray as xr
from scipy.ndimage import rotate
from datetime import datetime

from drama import constants as cnst
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.read_scenarios_wvmode as read_scenarios_wvmode
import stereoid.utils.tools as tools

# wavespectra is an optional package
try:
    import wavespectra

    has_wavespectra = True
except ModuleNotFoundError:
    has_wavespectra = False

# Define logger level for debug purposes
logger = logging.getLogger(__name__)


def read_scene(par):
    """Read, align, and derive fields for the configured input scene.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Forward-model configuration describing the input reader, scene,
        crop, rotation, resolution, and output settings.

    Returns
    -------
    tuple[dict, dict]
        The prepared model fields and a dictionary of their scene means.

    The function computes norms of wind and current fields, computes gradients and
    anomalies, and optionally writes the input scene to the run directory.
    The returned wind is the stress-equivalent wind U10s: when the
    configuration sets ``wind_is_u10s = False`` the scene wind is taken as U10
    and converted with U10s = U10 - TSC.
    """

    size_az         = getattr(par,'sizeaz')
    size_r          = getattr(par,'sizer')
    rot_angle       = getattr(par,'rot_angle')
    scene_file      = getattr(par,'scene_file')
    l1_resolution   = getattr(par,'l1_resolution')

    model_readers = {
        "California" : read_scenarios.read_scenario_California,
        "DALES": read_scenarios.read_scenario_DALES_KNMI,
        "Ifremer": read_scenarios.read_scenario_ifremer,
        "xarray": read_scenarios.read_scenario_xarray,
        "Med": read_scenarios.read_scenario_med,
        "swath": read_scenarios.read_scenario_swath,
        "wv_mode_ifremer": read_scenarios_wvmode.read_scenario_wv_mode_ifremer,
    }
    
    read_function = model_readers[getattr(par,'model_reader')]
    # Sparse scenes hold unrelated points (one S1 WV imagette per cell), so nothing may
    # be derived from neighbouring cells
    sparse = getattr(par,'model_reader') == 'wv_mode_ifremer'

    if getattr(par,'model_reader') == 'swath':
        model, dx = read_function(scene_file, par)

    elif sparse:
        model, dx = read_function(par)

    else:
        model_all, dx = read_function(scene_file, smp_out=l1_resolution, rot_angle=rot_angle)
        # crop
        model = cut_scene(model_all, l1_resolution, size_az, size_r)
        model['az'] = np.arange(size_az[0],size_az[1],l1_resolution)
        model['grg'] = np.arange(size_r[0],size_r[1],l1_resolution)
    
    for key in list(model.keys()):
        _shp = len(np.shape(model[key]))
        
        if _shp == 3:
            model[f"{key}_u"] = model[key][:, :, 0]
            model[f"{key}_v"] = model[key][:, :, 1]
            del model[key]

    # The workbench works with the stress-equivalent wind, U10s = U10 - TSC
    wind_type = 'U10s'
    if not getattr(par, 'wind_is_u10s', True):
        model["wnd_u"] = model["wnd_u"] - model["tsc_u"]
        model["wnd_v"] = model["wnd_v"] - model["tsc_v"]
        wind_type = 'U10'

    model["wnd_norm"]   = np.sqrt(model["wnd_u"] ** 2 + model["wnd_v"] ** 2)
    model["wnd_dir"]    = np.arctan2(model["wnd_v"], model["wnd_u"])
    
    # Filter land areas. Not for the sparse WV scene: its WW3 run has no currents
    # and the imagettes are over the open ocean.
    if not sparse:
        tsc         = np.sqrt(model['tsc_u']**2 + model['tsc_v']**2)
        tsc_mask    = tsc < 1e-6
        model["wnd_u"][tsc_mask]    = np.nan
        model["wnd_v"][tsc_mask]    = np.nan
        model["wnd_norm"][tsc_mask] = np.nan
        model["wnd_dir"][tsc_mask]  = np.nan
        model["tsc_u"][tsc_mask]    = np.nan
        model["tsc_v"][tsc_mask]    = np.nan

    # Mask values with wind speed less than 2
    wnd_mask                    = model["wnd_norm"] < 2
    model["wnd_u"][wnd_mask]    = np.nan
    model["wnd_v"][wnd_mask]    = np.nan
    model["wnd_norm"][wnd_mask] = np.nan
    model["wnd_dir"][wnd_mask]  = np.nan
    if not sparse:  # sparse: NaN currents would spread to unrelated cells through the gradients
        model["tsc_u"][wnd_mask]    = np.nan
        model["tsc_v"][wnd_mask]    = np.nan

    # Project current to estimate roughly interior currents:
    model["ic_u"], model["ic_v"] = project_deep_currents(model["tsc_u"], model["tsc_v"])
    model["dx"] = dx
    model["dy"] = dx
    # mean values
    mean_model = {}
    for key in model.keys():
        mean_model[key] = np.mean(model[key])

    # compute divergence of currents
    # TODO: recompute accurate divergence and gradient
    # Here dx = dy
    
    # For testing wave breaking
    # Dont forget to turn this back off!!!!
    # model["tsc_u"] = 0.0 * model["tsc_u"]
    # model["tsc_v"] = 0.0 * model["tsc_v"]
    
    model["dudy"], model["dudx"] = np.gradient(model["tsc_u"], dx, dx)
    model["dvdy"], model["dvdx"] = np.gradient(model["tsc_v"], dx, dx)

    model["dicudy"], model["dicudx"] = np.gradient(model["ic_u"], dx, dx)
    model["dicvdy"], model["dicvdx"] = np.gradient(model["ic_v"], dx, dx)
    model["longitude"] = model["lon"]
    model["latitude"] = model["lat"]

    # compute SST  and wind norm anomalies
    for key in ("sst", "wnd_norm"):
        if key in model.keys():
            model[key][wnd_mask]    = np.nan
            # variations should not be too big and scene size also not too large
            model[f"{key}_anomaly"] = model[key] - mean_model[key]

    # Store rotation of the scene as an azimuth angle of the 
    # S-1 grg vector in right-handed convention
    if getattr(par,'model_reader') == 'swath' or sparse:
        phi_r = -model['rot_angle']
    else:
        phi_r = -rot_angle * np.pi/180 * np.ones_like(model['wnd_u'])
        
    phi_r = (phi_r+np.pi) % (2*np.pi) - np.pi
    model['phi_r'] = phi_r
    
    if getattr(par,'save_input_scene'):
        model_out = xr.Dataset(
            data_vars = {
                'wnd_u': (('az','grg'), model['wnd_u']),
                'wnd_v': (('az','grg'), model['wnd_v']),
                'tsc_u': (('az','grg'), model['tsc_u']),
                'tsc_v': (('az','grg'), model['tsc_v']),
            },
            coords = {
                "az": model['az'], 
                "grg": model['grg'], 
                "latitude": (("az","grg"), model['lat']), 
                "longitude": (("az","grg"), model['lon']),
                "phi_r": (("az","grg"), model['phi_r']),
            },
            attrs= {
                'scenario': getattr(par,'scenario'),
                'wind_type': wind_type,
            }
        )
        
        if getattr(par,'model_reader') == 'swath':
            model_out.attrs['track'] = int(getattr(par,'orbit_num'))
            model_out.attrs['ascending'] = int(getattr(par,'ascending'))

        elif sparse:
            model_out.attrs['ascending'] = int(getattr(par,'ascending'))
            model_out.attrs['spec_file'] = getattr(par,'spec_file')
            model_out['station'] = (('az','grg'), model['ws_station'],
                                    {'long_name': 'station index in spec_file, -1 if empty'})

        else:
            model_out.attrs['rot_angle'] = getattr(par,'rot_angle')
        
        if 'sst' in model.keys():
            model_out['sst'] = (('az','grg'), model['sst'])
        
        # Set the output path
        run_dir = getattr(par,'run_dir')
        os.makedirs(run_dir, exist_ok=True)
        scene_dir = os.path.join(run_dir,'input_scene')
        os.makedirs(scene_dir, exist_ok=True)
        model_out.to_netcdf(os.path.join(scene_dir,'input_scene.nc'))
        
        # Plot scene (for debugging)
        # from stereoid.oceans.visualization import geo_plot
        # geo_plot.plot_scene(model_out,'u10s',vmax=10)
        

    return model, mean_model


def read_scene_xr(
    scn_file: str,
    size_cut: list,
    read_function,
    rot_angle: float,
    l1_resolution: float = 1e3,
):
    """Read california data and SWAN data
    Image size, let us arbitrarily do (20,20)
    For now set the rotation angle to zero, so that the input grids can be
    aligned properly
    Otherwise, make sure that you run SWAN on the according, rotated gridi
    as well
    Parameters:
    ----------
    scn_file: str
        scn_file path
    size_cut: list
        min and max of the area to be processed
    read_function: function
        read function for the model
    rot_angle: float
        angle to rotate the grid (in degrees)

    Returns:
    --------
    dict
        model xarray (wnd_u, wnd_v, tsc_u, tsc_v, wnd_norm, wnd_dir
                           ic_u, ic_v, dx, dy, dudy, dudx, dvdy, dvdx,
                           dicudy, dicudx, dicvdy, dicvdx,...)
    dict
        model mean dictionnary with sst and wnd_norm mean
    """
    
    model_all, dx = read_function(scn_file, smp_out=l1_resolution, rot_angle=rot_angle)
    
    # Cut model:
    model = cut_scene(model_all, dx, size_cut[0], size_cut[1])
    for key in list(model.keys()):
        _shp = len(np.shape(model[key]))
        if _shp == 3:
            model[f"{key}_u"] = model[key][:, :, 0]
            model[f"{key}_v"] = model[key][:, :, 1]
            del model[key]

    wnd_norm = np.sqrt(model["wnd_u"] ** 2 + model["wnd_v"] ** 2)
    # Replace values that give norm less than 1 with values that will
    # give a norm of at least 4.
    wnd_norm_less_than_one_index = wnd_norm < 1
    # Preserve the ratio of the two components so that the direction
    # of the wind is not changed.
    model["wnd_u"][wnd_norm_less_than_one_index] = 4
    model["wnd_norm"] = np.sqrt(model["wnd_u"] ** 2 + model["wnd_v"] ** 2)
    model["wnd_dir"] = np.arctan2(model["wnd_v"], model["wnd_u"])

    # Project current to estimate roughly interior currents:
    model["ic_u"], model["ic_v"] = project_deep_currents(model["tsc_u"], model["tsc_v"])
    model["dx"] = dx
    model["dy"] = dx
    # mean values
    mean_model = {}
    for key in model.keys():
        mean_model[key] = np.mean(model[key])

    # compute divergence of currents
    # TODO: recompute accurate divergence and gradient
    # Here dx = dy
    model["dudy"], model["dudx"] = np.gradient(model["tsc_u"], dx, dx)
    model["dvdy"], model["dvdx"] = np.gradient(model["tsc_v"], dx, dx)

    model["dicudy"], model["dicudx"] = np.gradient(model["ic_u"], dx, dx)
    model["dicvdy"], model["dicvdx"] = np.gradient(model["ic_v"], dx, dx)
    model["longitude"] = model["lon"]
    model["latitude"] = model["lat"]

    # compute SST  and wind norm anomalies
    for key in ("sst", "wnd_norm"):
        # variations should not be too big and scene size also not too large
        model[f"{key}_anomaly"] = model[key] - mean_model[key]
    return model, mean_model


def cut_scene(dic_model: dict, dx: float, sizeaz: list, sizer: list):
    """Crop model fields to the configured azimuth and range extent.

    Parameters
    ----------
    dic_model : dict
        Scene fields whose first two dimensions are azimuth and range.
    dx : float
        Source grid spacing in metres.
    sizeaz : sequence[float] or None
        Lower and upper crop bounds in azimuth metres.
    sizer : sequence[float] or None
        Lower and upper crop bounds in range metres.

    Returns
    -------
    dict
        Scene fields sliced to the requested extent; fields with unsupported
        dimensionality are omitted.

    This helper converts the physical crop bounds to grid indices and applies
    the resulting slices to each supported scene field.
    """
    # Cut size to IWS range
    dy = dx * 1.0
    
    if sizeaz is None or sizer is None:
        slicex = slice(None)
        slicey = slice(None)
    else:
        slicex = slice(int(sizeaz[0] / dy), int(sizeaz[1] / dy))
        slicey = slice(int(sizer[0] / dx), int(sizer[1] / dx))
        
    dic_out = {}
    for key, var in dic_model.items():
        _shp = len(np.shape(var))
        if _shp == 2:
            dic_out[key] = dic_model[key][slicex, slicey]
        elif _shp == 3:
            dic_out[key] = dic_model[key][slicex, slicey, :]
        else:
            logger.debug(f"{key} shape not handled by cut_scene function")
    # xs = dx * np.arange(tsc.shape[1])
    # ys = dy * np.arange(tsc.shape[0])
    return dic_out


def construct_swan_filepath(
    swan_path: str, swan_dir: str, sizeaz: Sequence = None, sizer: Sequence = None
) -> str:
    """
    Constructs the path to the SWAN netCDF file.

    The file name includes the boundaries of the azimuth and range coordinates
    if those are passed to the function as arguments. The file name constructed
    has the format:
    {swan_ascii_filename}_x_{min_range}_{max_range}_y_{min_azimuth}_{max_azimuth}

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate (Default Value is None).
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate (Default value is None).

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    input_file_name, _ = os.path.splitext(os.path.basename(swan_path))
    if (sizer is None) or (sizeaz is None):
        filename = os.path.join(swan_dir, input_file_name + ".nc")
    else:
        xmin, xmax = sizer
        ymin, ymax = sizeaz
        xy = f"x_{int(xmin // 1000):03}_{int(xmax // 1000):03}_y_{int(ymin // 1000):03}_{int(ymax // 1000):03}"
        filename = os.path.join(swan_dir, input_file_name + "_" + xy + ".nc")
    return filename


def prepare_wave_spectrum(par, model):
    """Read the long-wave spectra and prepare them for the forward model.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Forward-model configuration (``spec_model``, ``spec_file``, ``model_reader``,
        ``rot_angle`` and, for SWAN, the scene crop).
    model : dict
        Prepared scene fields from ``read_scene``. Used for the scene rotation of the
        swath reader and for the stations of a sparse scene (``ws_station``).

    Returns
    -------
    xarray.Dataset or None
        Spectra in m^2 Hz^-1 degree^-1 in the nautical convention, rotated to the
        scene grid; ``None`` if ``spec_model`` is neither SWAN nor WW3.

    WW3 spectra are converted from m^2 Hz^-1 rad^-1 and the oceanographic convention.
    For a sparse scene (a set of WV vignettes) only the scene's stations are kept and no global rotation is
    applied: each cell's spectrum is rotated by its own ``model['rot_angle']`` in the
    spectrum tools.
    """
    if getattr(par,'spec_model') == 'SWAN':
        sizeaz      = getattr(par,'sizeaz')
        sizer       = getattr(par,'sizer')
        rot_angle   = getattr(par,'rot_angle')

        if getattr(par,'read_from_netcdf',False):
            swan_nc_file = construct_swan_filepath(getattr(par,'spec_file'), getattr(par,'swan_dir'), sizeaz, sizer)
            print(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
            ws = xr.open_dataset(swan_nc_file)

            import matplotlib.pyplot as plt
            plt.imshow(ws.efth.isel(station=1,time=0).values)
        else:
            print(f"Read SWAN spectra from {getattr(par,'spec_file')}")
            ws = read_swan_spectra(getattr(par,'spec_file'), sizeaz, sizer,getattr(par,'swan_as_nc',True), rot_angle)
            ind = np.isnan(ws['efth'][0, :, 0, 0].values)
            ws['efth'][0, ind, :, :] = ws['efth'][0, 0, :, :]
            # find the index of the first element that is not nan
            not_nan_index = (~ind).nonzero()[0][0]
            # nonzero returns a tuple of an array so index twice
            ws['efth'][0, ind, :, :] = ws['efth'][0, not_nan_index, :, :]

    elif getattr(par,'spec_model') == 'WW3':
        print(f"Reading WWIII long-wave spectra from {getattr(par,'spec_file')}")
        ws = xr.open_dataset(getattr(par,'spec_file'))

        # Select time
        if 'time' in ws.coords and ws.time.size > 1:
            time = datetime.strptime(getattr(par,'time'),'%Y-%m-%dT%H:%M')
            ws = ws.sel(time=time).squeeze()

        # Change order of dimensions to match those of SWAN.
        if 'lat' in ws.dims and 'lon' in ws.dims:
            ws = ws.transpose("lat", "lon", "freq", "dir")
        elif 'lat' in ws.coords and 'lon' in ws.coords:
            ws = ws.transpose("station", "freq", "dir")

        # Sparse scene: keep only the stations used by this scene
        if 'ws_station' in model:
            ws = ws.sel(station=np.unique(model['ws_station'][model['ws_station'] >= 0]))

        # Convert the spectrum from m^2 Hz^-1 rad^-1 to m^2 Hz^-1 degree^-1
        ws["efth"] = ws.efth * np.pi / 180

        # Convert from the oceanographic convention to the nautical to
        # match our saved SWAN data.
        ws = ws.assign_coords({"dir": (ws.dir + 180) % 360})
        ws = ws.sortby("dir")

        # Apply rotation angle to wave spectrum
        if getattr(par,'model_reader') == 'swath':
            # Rotation is approximately constant in azimuth, only varies a little in range
            rot_angle = np.nanmean(model['rot_angle'] * 180/np.pi)
        elif 'ws_station' in model:
            # Sparse scene: each cell's spectrum is rotated by its own model['rot_angle']
            # in the spectrum tools
            rot_angle = 0.0
        else:
            rot_angle = getattr(par,'rot_angle')

        ws = ws.assign_coords({"dir": (ws.dir - rot_angle) % 360})
        ws = ws.sortby("dir")

    else:
        ws = None

    return ws


def read_wave_spectra(par, model=None, rot_angle=None):
    """
    Reads an input directional wave spectra file from either SWAN or WW3, 
    converts to m^2 Hz^-1 degree^-1 and Nautical convetion.
    """
    
    if getattr(par,'spec_model') == 'SWAN':
        sizeaz      = getattr(par,'sizeaz')
        sizer       = getattr(par,'sizer')
        rot_angle   = getattr(par,'rot_angle')
        
        if getattr(par,'read_from_netcdf',False):
            swan_nc_file = construct_swan_filepath(getattr(par,'spec_file'), getattr(par,'swan_dir'), sizeaz, sizer)
            print(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
            ws = xr.open_dataset(swan_nc_file)

            # Plot a spectrum (for debugging)
            # import matplotlib.pyplot as plt
            # plt.imshow(ws.efth.isel(station=1,time=0).values)
        else:
            print(f"Read SWAN spectra from {getattr(par,'spec_file')}")
            ws = read_swan_spectra(getattr(par,'spec_file'), sizeaz, sizer,getattr(par,'swan_as_nc',True), rot_angle)
            ind = np.isnan(ws['efth'][0, :, 0, 0].values)
            ws['efth'][0, ind, :, :] = ws['efth'][0, 0, :, :]
            # find the index of the first element that is not nan
            not_nan_index = (~ind).nonzero()[0][0]
            # nonzero returns a tuple of an array so index twice
            ws['efth'][0, ind, :, :] = ws['efth'][0, not_nan_index, :, :]

    elif getattr(par,'spec_model') == 'WW3': 
        print(f"Reading WWIII long-wave spectra from {getattr(par,'spec_file')}")
        ws = xr.open_dataset(getattr(par,'spec_file'))
    
        # Select time
        if 'time' in ws.coords and ws.time.size > 1:
            time = datetime.strptime(getattr(par,'time'),'%Y-%m-%dT%H:%M')
            ws = ws.sel(time=time).squeeze()
    
        # Change order of dimensions to match those of SWAN.
        if 'lat' in ws.dims and 'lon' in ws.dims:
            ws = ws.transpose("lat", "lon", "freq", "dir")
        elif 'lat' in ws.coords and 'lon' in ws.coords:
            ws = ws.transpose("station", "freq", "dir")

        # Convert the spectrum from m^2 Hz^-1 rad^-1 to m^2 Hz^-1 degree^-1
        ws["efth"] = ws.efth * np.pi / 180

        # Convert from the oceanographic convention to the nautical to
        # match our saved SWAN data.
        ws = ws.assign_coords({"dir": (ws.dir + 180) % 360})
        ws = ws.sortby("dir")
        
        # Apply rotation angle to wave spectrum
        if rot_angle == None:
            if getattr(par,'model_reader') == 'swath':
                # Rotation is approximately constant in azimuth, only varies a little in range
                rot_angle = np.nanmean(model['rot_angle'] * 180/np.pi)
            else:
                rot_angle = getattr(par,'rot_angle')

        ws = ws.assign_coords({"dir": (ws.dir - rot_angle) % 360})
        ws = ws.sortby("dir")
        
        # Visulize the spectrum (for debugging)
        # wsplt.plot_polar_efth(ws,lat=48.8,lon=-5.25,figsize=(8,6), rad_lims=(0,0.6), db=True, vmin=-40, vmax=-20, style='nautical')
        
    else:
        ws = None   

    return ws

def partition_swan_spectra(
    swan_path: str, swan_dir: str, sizeaz: Sequence, sizer: Sequence
) -> str:
    """
    Reads the output of the SWAN model, partitions it into a smaller dataset and
    stores the result as netCDF.

    The output of swan can be large, in the order of GB. Partitioning it, and
    saving the smaller partitioned dataset into netCDF format can be useful as
    it allows the creation of smaller test cases.

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate.
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate.

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    if not has_wavespectra:
        logger.error(
            "Reading the output of SWAN in ASCII requires the wavespectra package"
        )
        raise ImportError
    logger.debug("Read swan dataset.")
    ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
    logger.debug("End read swan.")
    ymin, ymax = sizeaz
    xmin, xmax = sizer
    Iy = (ws.lat >= ymin) & (ws.lat < ymax)
    Ix = (ws.lon >= xmin) & (ws.lon < xmax)
    logger.debug("Partioning data.")
    ws = ws.where(Ix & Iy, drop=True)
    out_file = construct_swan_filepath(swan_path, swan_dir, sizeaz, sizer)
    logger.debug(f"Saving output to netcdf at {out_file}")
    ws.to_netcdf(out_file)
    return out_file

def resample_ww3_spectra(ws,rot_angle,sizeaz,sizer):

    # Spatial sampling
    cos_lat = np.cos(np.radians(ws.lat.values[0, 0]))

    dx_in = np.sqrt((np.radians(ws.lon.values[0, 1] - ws.lon.values[0, 0]) * cos_lat * cnst.r_earth) ** 2 
                  + (np.radians(ws.lat.values[0, 1] - ws.lat.values[0, 0]) * cnst.r_earth) ** 2)

    dy_in = np.sqrt((np.radians(ws.lon.values[1, 0] - ws.lon.values[0, 0]) * cos_lat * cnst.r_earth) ** 2 
                  + (np.radians(ws.lat.values[1, 0] - ws.lat.values[0, 0]) * cnst.r_earth) ** 2)

    # indices for interpolation/rotation of wave spectra
    x_loc = np.array(np.arange(ws.lon.values.shape[1]))*dx_in
    y_loc = np.array(np.arange(ws.lon.values.shape[0]))*dy_in
    shp = (np.unique(y_loc).shape[0], np.unique(x_loc).shape[0])
    ix_loc = np.arange(0, shp[1])
    iy_loc = np.arange(0, shp[0])
    ix_temp = np.outer(ix_loc, np.ones(shp[0])).T
    iy_temp = np.outer(iy_loc, np.ones(shp[1]))
    ix_rot = rotate(ix_temp, rot_angle)
    iy_rot = rotate(iy_temp, rot_angle)
    i_rot = np.round(iy_rot) * shp[1] + np.round(ix_rot)
    i_rot = i_rot.astype(dtype="int")
    dx = x_loc[1] - x_loc[0]
    # new x and y radar coordinates
    SHP = i_rot.shape
    x_rad = np.arange(SHP[1]) * dx
    y_rad = np.arange(SHP[0]) * dx
    Ix = (x_rad >= sizer[0]) & (x_rad < sizer[1])
    Iy = (y_rad >= sizeaz[0]) & (y_rad < sizeaz[1])
    x_rad = np.outer(x_rad, np.ones(SHP[0])).T
    y_rad = np.outer(y_rad, np.ones(SHP[1]))
    x_rad = x_rad[Iy, :]
    y_rad = y_rad[Iy, :]
    i_rad = i_rot[Iy, :]
    x_rad = x_rad[:, Ix]
    y_rad = y_rad[:, Ix]
    i_rad = i_rad[:, Ix]
    X_vec = x_rad.ravel()
    Y_vec = y_rad.ravel()
    I_vec = i_rad.ravel()
        
    # create a new dataset
    efth    = ws["efth"].values.reshape((ws.dir.shape[0],ws.freq.shape[0],shp[0]*shp[1]))
    
    # FIXME: whether to add or subtract the rotation angle from the directions is very tricky, check this
    dir     = np.mod(ws["dir"].values + rot_angle, 360)
    freq    = ws["freq"].values
    
    ws = xr.Dataset({
            "efth": (("dir", "freq", "site"), efth[:, :, I_vec]),
            "lon": (("site"), X_vec),
            "lat": (("site"), Y_vec),},
        coords={
            # "time": np.ones(1),
            "site": range(1, len(X_vec) + 1),
            "freq": freq,
            "dir": dir}
    )
    ws = ws.expand_dims({'time': 1})
    return ws

def read_swan_spectra(
    swan_path: str, sizeaz: list, sizer: list, netcdf: bool = True, rot_angle: float = 0
):  # -> wavespectra.specdataset.SpecDataset:
    """Read a SWAN spectrum and select the model area used by the scene.

    Parameters
    ----------
    swan_path : str
        Path to the SWAN spectrum file.
    sizeaz : list[float]
        Lower and upper azimuth bounds used to crop the scene.
    sizer : list[float]
        Lower and upper range bounds used to crop the scene.
    netcdf : bool, default=True
        Read the input as NetCDF; when false, read SWAN ASCII via wavespectra.
    rot_angle : float, default=0
        Scene rotation angle in degrees.

    Returns
    -------
    xarray.Dataset
        Cropped spectrum dataset, with its spatial sampling rotated when
        ``rot_angle`` is nonzero.

    The function loads the SWAN data, crops it to the requested scene, and
    maps rotated spectra onto the SAR-aligned grid when needed.
    """
    if netcdf:
        logger.debug(f"Reading SWAN model from netcdf at {swan_path}.")
        ws = xr.open_dataset(swan_path)
    else:
        if not has_wavespectra:
            logger.error(
                "Reading the output of SWAN in ASCII requires the wavespectra package"
            )
            raise ImportError
        logger.debug(f"Reading SWAN model in ASCII format at {swan_path}.")
        ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
        logger.debug("Finished reading SWAN model.")
    if np.isclose(rot_angle, 0):
        Iy = (ws.lat >= sizeaz[0]) & (ws.lat < sizeaz[1])
        Ix = (ws.lon >= sizer[0]) & (ws.lon < sizer[1])
        ws = ws.where(Ix & Iy, drop=True)
    else:
        # indices for interpolation/rotation of wave spectra
        x_loc = np.array(ws.lon.values)
        y_loc = np.array(ws.lat.values)
        shp = (np.unique(y_loc).shape[0], np.unique(x_loc).shape[0])
        ix_loc = np.arange(0, shp[1])
        iy_loc = np.arange(0, shp[0])
        ix_temp = np.outer(ix_loc, np.ones(shp[0])).T
        iy_temp = np.outer(iy_loc, np.ones(shp[1]))
        ix_rot = rotate(ix_temp, rot_angle)
        iy_rot = rotate(iy_temp, rot_angle)
        i_rot = np.round(iy_rot) * shp[1] + np.round(ix_rot)
        i_rot = i_rot.astype(dtype="int")
        dx = x_loc[1] - x_loc[0]
        # new x and y radar coordinates
        SHP = i_rot.shape
        x_rad = np.arange(SHP[1]) * dx
        y_rad = np.arange(SHP[0]) * dx
        Ix = (x_rad >= sizer[0]) & (x_rad < sizer[1])
        Iy = (y_rad >= sizeaz[0]) & (y_rad < sizeaz[1])
        x_rad = np.outer(x_rad, np.ones(SHP[0])).T
        y_rad = np.outer(y_rad, np.ones(SHP[1]))
        x_rad = x_rad[Iy, :]
        y_rad = y_rad[Iy, :]
        i_rad = i_rot[Iy, :]
        x_rad = x_rad[:, Ix]
        y_rad = y_rad[:, Ix]
        i_rad = i_rad[:, Ix]
        X_vec = x_rad.ravel()
        Y_vec = y_rad.ravel()
        I_vec = i_rad.ravel()
        # create a new dataset
        # FIXME: whether to add or subtract the rotation angle from the directions is very tricky, check this
        ws = xr.Dataset(
            {
                "efth": (
                    ("time", "site", "freq", "dir"),
                    ws["efth"].values[:, I_vec, :, :],
                ),
                "lon": (("site"), X_vec),
                "lat": (("site"), Y_vec),
            },
            coords={
                "time": np.ones(1),
                "site": range(1, len(X_vec) + 1),
                "freq": ws["freq"].values,
                "dir": np.mod(ws["dir"].copy() + rot_angle, 360),
            },
        )
        
    ws = ws.sortby("dir")    
    return ws


def project_deep_currents(tsc_u: np.ndarray, tsc_v: np.ndarray):
    """Estimate interior currents by smoothing the surface-current fields.

    Parameters
    ----------
    tsc_u : numpy.ndarray
        Eastward surface-current component.
    tsc_v : numpy.ndarray
        Northward surface-current component.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Smoothed eastward and northward interior-current components.

    The estimate uses a 3-by-3 mean filter as a simple approximation of
    current attenuation with depth.
    """
    ic_u = np.zeros(tsc_u.shape)
    ic_v = np.zeros(tsc_v.shape)
    # interior currents
    ic_u = scipy.signal.convolve2d(tsc_u, np.ones((3, 3)) / 3 / 3, "same")
    ic_v = scipy.signal.convolve2d(tsc_v, np.ones((3, 3)) / 3 / 3, "same")
    return ic_u, ic_v


def generate_wind(nb_points: int, wnd_norm: float) -> dict:
    """Fake wind scene to compute LUT
    Parameters:
    -----------
    nb_points: int
        number of points in range
    wnd_norm: float
        Norm of wind in m/s
    Returns
    -----------
    dict
        model dictionnary (wnd_dir, wnd_norm, wnd_u, wnd_v, wnd_anomaly)
    """
    model = {}
    # model["wnd_norm"]     = np.array([np.arange(0, 30, 2),] * nb_points).T
    model["wnd_dir"]        = np.array([np.arange(0, 361, 10),]* nb_points).T
    model["wnd_dir"]        = np.deg2rad(model["wnd_dir"])
    model["wnd_norm"]       = np.full(model["wnd_dir"].shape, wnd_norm)
    model["wnd_u"]          = wnd_norm * np.cos(model["wnd_dir"])
    model["wnd_v"]          = wnd_norm * np.sin(model["wnd_dir"])
    model["wnd_anomaly"]    = model["wnd_norm"] - np.mean(model["wnd_norm"])
    
    return model
