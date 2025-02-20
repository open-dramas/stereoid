import xarray as xr 
import matplotlib.pyplot as plt
import numpy as np

import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.read_scenario_California as read_scenario_California
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.scene_tools as scene_tools

# Radar observables
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/Scenarios/California/nrcs_L1_All_obs_nonoise_California_R13_S01_400_05.nc", engine="netcdf4")
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/Scenarios/California/imacs_L1_All_obs_California_R13_S01_400_05.nc")
# data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/Scenarios/California/dop_L1_All_obs_nonoise_California_R13_S01_400_05.nc")

# Modeled ocean state
#data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/Scenarios/California/All_obs_California_R13_S01_400_05_model.nc")

# Level 2 Inversion
data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/L2_All_obs_California_R13_S01_400_05.nc")

# plotData = data.nrcs[:,:,0,1]
# plotData = data.imacs[:,:,0,1]
# plotData = data.dop[:,:,0,0]
# plotData = data.sst
plotData = np.sqrt(np.array(data.wnd_u)**2+np.array(data.wnd_v)**2)

minx = np.min(data.longitude)
maxx = np.max(data.longitude)
miny = np.min(data.latitude)
maxy = np.max(data.latitude)

# minx = np.min(sizer)
# maxx = np.max(sizer)
# miny = np.min(sizeaz)
# maxy = np.max(sizeaz)

plt.imshow(plotData,
cmap='RdBu_r', # colormap of choice
aspect='auto', # don't force square pixels
interpolation='none', # getting rid of default bilinear interpolation
extent=(minx,maxx, miny, maxy), #setting the axis to something better than pixel index
#vmin=np.nanmin(plotData),vmax=np.nanmax(plotData)) # setting colorscale min and max
vmin=10,vmax=15,
origin='lower')
cbar=plt.colorbar()
cbar.set_label('Wind speed (m/s)')
plt.title('Inversion')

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

sst   = model['sst']
wnd_u = model['wnd_u']
wnd_v = model['wnd_v']
tsc_u = model['tsc_u']
tsc_v = model['tsc_v']
lon   = model['lon']
lat   = model['lat']

wnd  = np.sqrt(wnd_u**2 + wnd_v**2)

# Plot
minx = np.min(lon)
maxx = np.max(lon)
miny = np.min(lat)
maxy = np.max(lat)

plt.figure()
plt.imshow(wnd,
           cmap='RdBu_r',
           extent=(minx,maxx, miny, maxy), #setting the axis to something better than pixel index
           vmin=10,vmax=15,
           origin='lower')
cbar=plt.colorbar()
plt.title('Model')
cbar.set_label('Wind speed (m/s)')
