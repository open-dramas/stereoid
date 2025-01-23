import xarray as xr 
import matplotlib.pyplot as plt
import numpy as np

import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.read_scenario_California as read_scenario_California
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.visualization.geo_plot as gplt

# Level 2 Inversion
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_T01_S03_400_10_2025-01-15_1544.nc")
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_T01_S03_400_10_2025-01-15_1550.nc")
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_T01_S03_400_10_2025-01-15_1602.nc")
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_T01_S03_400_10_2025-01-15_1608.nc")
data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_T01_S03_400_10_2025-01-15_1619.nc")


# ------- Wind speed ---------

# vmin = data['wnd_u'].min()
# vmax = data['wnd_u'].max()
# vmin = -15
# vmax = 15

# lat_range = [data.latitude.values[2:-2].min(), data.latitude.values[2:-2].max()]
# lon_range = [data.longitude.values[2:-2].min(), data.longitude.values[2:-2].max()]

# gplt.geoplot(data, "wnd_u", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
#                          lat_range=lat_range, lon_range=lon_range,
#                          basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
#                          txt=["Wind Speed U"])

# vmin = data['wnd_v'].min()
# vmax = data['wnd_v'].max()
# vmin = -15
# vmax = 15

# gplt.geoplot(data, "wnd_v", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
#                          lat_range=lat_range, lon_range=lon_range,
#                          basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
#                          txt=["Wind Speed V"])

data['wnd_norm'] = np.sqrt(data['wnd_v']**2+data['wnd_v']**2)
# vmin = data['wnd_norm'].min()
# vmax = data['wnd_norm'].max()
vmin=0
vmax=25
lat_range = [data.latitude.values[2:-2].min(), data.latitude.values[2:-2].max()]
lon_range = [data.longitude.values[2:-2].min(), data.longitude.values[2:-2].max()]

# gplt.geoplot(data, "wnd_norm", cmap='Blues_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
#                          lat_range=lat_range, lon_range=lon_range,
#                          basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
#                          txt=["Wind Speed Norm (Inversion)"])

u10s = np.stack([data.wnd_u, data.wnd_v], axis=-1)
u10s = gplt.rot_vect(u10s, northing_rad=-np.radians(14+90+10))
data["U10s"] = (['az', 'grg'], np.linalg.norm(u10s, axis=-1))
gplt.geoquiver(data, u10s, decim=11, basedata=data, bvarname='wnd_norm', sat='S1', figsize=(5, 10), 
               vmin=0, vmax=0.01, cmap="gray_r", 
               bmin=5, bmax=15, bcmap='cividis', alpha=0.5, scale=300, widths=1,txt='U10s (m/s)', 
               db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)





# load param file
param_file_fwd = '/Users/pconroy/postdoc/code/stereoid/PAR/params_scientific_workbench_phil_test.py'
par = tools.load_python_file(param_file_fwd)

# Read the input model data
sizeaz = par.sizeaz
sizer = par.sizer
rot_angle = par.rot_angle
model_readers = {"California" : read_scenario_California.read_scenario_California,
                 "DALES": read_scenarios.read_scenario_DALES_KNMI,
                 "Ifremer": read_scenarios.read_scenario_ifremer}

model, _ = scene_tools.read_scene(par.scn_file, (sizeaz, sizer),
                                  model_readers[par.model_reader], rot_angle,
                                  l1_resolution=par.l1_resolution)

modelData = xr.Dataset(
    data_vars=dict(
        sst         = (["az", "grg"], model['sst']),
        wnd_u       = (["az", "grg"], model['wnd_u']),
        wnd_v       = (["az", "grg"], model['wnd_v']),
        wnd_norm    = (["az", "grg"], model['wnd_norm']),
        tsc_u       = (["az", "grg"], model['tsc_u']),
        tsc_v       = (["az", "grg"], model['tsc_v'])),
    coords=dict(
        longitude   = (["az", "grg"], model['longitude']),
        latitude    = (["az", "grg"], model['latitude'])),
    attrs=dict(
        dx          = model['dx'],
        dy          = model['dy'],
        description ="From ocean_lionel.mat"),)
    

# Plot difference map
wnd_err = data.wnd_norm - modelData.wnd_norm
data["wnd_err"] = (['az', 'grg'], wnd_err.data)


gplt.geoplot(data, "wnd_err", cmap='RdBu_r', vmin=-5, vmax=5, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None,txt=["U10s Error (m/s)"])

wind_rmse = np.sqrt(np.nanmean(np.power(wnd_err.data,2)))
print(f'Wind speed RMSE = {wind_rmse:.3f}')

## --------- Plot input scene for comparison -----------
# gplt.geoplot(modelData, "wnd_norm", cmap='Blues_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
#                          lat_range=lat_range, lon_range=lon_range,
#                          basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
#                          txt=["Wind Speed Norm (Input Scene)"])



# ------- Currents ---------

tsc = np.stack([data['tsc_u'], data['tsc_v']], axis=-1)
tsc = gplt.rot_vect(tsc, northing_rad=-np.radians(14+90+10))
data["tsc_norm"] = (['az', 'grg'], np.linalg.norm(tsc, axis=-1))
gplt.geoquiver(data, tsc, decim=11, basedata=data, bvarname='tsc_norm', sat='S1', figsize=(5, 10), 
               vmin=0, vmax=0.01, cmap="gray", 
               bmin=0, bmax=1.2, bcmap='plasma', alpha=0.5, scale=10, widths=1,txt='TSC (m/s)', 
               db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)

# Plot difference map
tsc_err = data.tsc_norm - modelData.tsc_norm
data["tsc_err"] = (['az', 'grg'], tsc_err.data)


gplt.geoplot(data, "wnd_err", cmap='RdBu_r', vmin=-5, vmax=5, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None,txt=["U10s Error (m/s)"])