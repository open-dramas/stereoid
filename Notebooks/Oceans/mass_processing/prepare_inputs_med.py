import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.interpolate import griddata

import drama.utils as drtls
from drama import constants as cnst
from stereoid.oceans.waves import wave_spectra
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.run_scenario as run_scenario
import stereoid.oceans.visualization.geo_plot as gplt
import stereoid.oceans.visualization.wave_spectra_plot as wsplt
import stereoid.oceans.forward_models.spectrum_tools as stools
import stereoid.utils.tools as tools

input_dir = '/project/harmony/Data/scenes/med/input_files'
output_dir = '/project/harmony/Data/scenes/med/combined'
months = np.sort(os.listdir(input_dir))

# Go through each month and create combined scene and wavespectra files

done_depth = 0

for month in months:
# for month in ['202203']:
# for month in ['202205']:
    
    # Get paths
    monthdir = os.path.join(input_dir,month)
    contents = os.listdir(monthdir)

    idx      = np.where(np.array([s.find('CROCO_WRFWIND') for s in contents]) == 0)[0][0]
    path_wnd = os.path.join(monthdir,contents[idx])
    
    idx      = np.where(np.array([s.find('CROCO_SURFACE') for s in contents]) == 0)[0][0]
    path_tsc = os.path.join(monthdir,contents[idx])

    path_ww3 = os.path.join(monthdir,'WW3_GRID','ww3.'+month+'.nc')
    path_ws  = os.path.join(monthdir,'WW3_STATIONS')

    # Combine scene data
    scene    = xr.merge([xr.open_dataset(path_wnd),xr.open_dataset(path_tsc)])
    scene    = scene.drop_vars('depth').squeeze() # This 'depth' value is empty
    scene    = scene.rename({'temp': 'sst'})
    
    # Wave breaking probability from WW3
    ww3_data = xr.open_dataset(path_ww3)
    
    # Interpolate WBT to 'scene' resolution and add
    ww3_data = ww3_data.rename({"latitude": "lat", "longitude": "lon"})
    ww3_data['lat'] = ww3_data.lat.values[:,0]
    ww3_data['lon'] = ww3_data.lon.values[0,:]
    if month != '202205':
        scene['wbt'] = ww3_data.wbt.interp_like(scene)
    scene['hs'] = ww3_data.hs.interp_like(scene)

    # Filter land areas
    tsc      = np.sqrt(scene.u.values**2+scene.v.values**2)
    scene    = scene.where(tsc>0.0)
    
    # Read and combine wavespectra
    ws_list = os.listdir(path_ws)
    ws_files = [os.path.join(path_ws, f) for f in ws_list if os.path.isfile(os.path.join(path_ws, f))]
    ws = xr.open_mfdataset(ws_files,engine='netcdf4',data_vars='all')
    # ws = ws.load()
    
    # Reformat data
    ws = ws.drop_vars('station_name').drop_dims('string40')
    ws = ws.rename({'frequency': 'freq'})
    ws = ws.rename({'direction': 'dir'})
    lat = ws['latitude'].values[0,:] # for some reason lat/lon have a time axis
    lon = ws['longitude'].values[0,:] # for some reason lat/lon have a time axis
    ws = ws.drop_vars('latitude')
    ws = ws.drop_vars('longitude')
    ws = ws.assign_coords(lat=('station', lat))
    ws = ws.assign_coords(lon=('station', lon))
    depth = ws['dpt'].values[0,:] # for some reason depth has a time axis
    ws['depth'] = ('station', depth)
    ws = ws.drop_vars('dpt')
    ws = ws.squeeze()

    # Interpolate depth and add to scene data
    if done_depth == 0:
        lon_grid, lat_grid = np.meshgrid(scene.lon.values, scene.lat.values)
        points = np.array((ws.lon.values, ws.lat.values)).T
        depth_interp = griddata(points, ws.depth.values, (lon_grid, lat_grid), method="linear")
        depth_interp = np.where(tsc[0,:,:]>0.0,depth_interp,np.nan)
        depth = xr.DataArray(
            depth_interp,
            coords={"lat": scene.lat.values, "lon": scene.lon.values},
            dims=("lat", "lon"),
            name="depth"
        )
        done_depth = 1

    scene['depth'] = depth
    
    # Save the combined scene and wavespectra of each month
    scene.to_netcdf(os.path.join(output_dir,'scene_data_med_'+month+'.nc'))
    print(f'saved scene {month}')
    # ws.to_netcdf(os.path.join(output_dir,'ws_data_med_'+month+'.nc'))
    # print(f'saved ws {month}')

