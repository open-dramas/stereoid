import xarray as xr 
import matplotlib.pyplot as plt
import numpy as np

import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.read_scenario_California as read_scenario_California
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.visualization.geo_plot as gplt

# Level 2 Inversion
data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_R13_S01_400_05.nc")

vmin = data['wnd_u'].min()
vmax = data['wnd_u'].max()

lat_range = [data.latitude.values[2:-2].min(), data.latitude.values[2:-2].max()]
lon_range = [data.longitude.values[2:-2].min(), data.longitude.values[2:-2].max()]

gplt.geoplot(data, "wnd_u", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
                         txt=["Wind Speed U"])

vmin = data['wnd_v'].min()
vmax = data['wnd_v'].max()

gplt.geoplot(data, "wnd_v", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
                         txt=["Wind Speed V"])

data['wnd_norm'] = np.sqrt(data['wnd_v']**2+data['wnd_v']**2)
vmin = data['wnd_norm'].min()
vmax = data['wnd_norm'].max()

gplt.geoplot(data, "wnd_norm", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
                         txt=["Wind Speed Norm"])

## --------- Plot input scene for comparison -----------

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
        sst         = (["r", "az"], model['sst']),
        wnd_u       = (["r", "az"], model['wnd_u']),
        wnd_v       = (["r", "az"], model['wnd_v']),
        wnd_norm    = (["r", "az"], model['wnd_norm']),
        tsc_u       = (["r", "az"], model['tsc_u']),
        tsc_v       = (["r", "az"], model['tsc_v'])),
    coords=dict(
        longitude   = (["r", "az"], model['longitude']),
        latitude    = (["r", "az"], model['latitude'])),
    attrs=dict(
        dx          = model['dx'],
        dy          = model['dy'],
        description ="From ocean_lionel.mat"),)
    

gplt.geoplot(modelData, "wnd_norm", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
                         lat_range=lat_range, lon_range=lon_range,
                         basedata=None, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15,
                         txt=["Wind Speed Norm"])