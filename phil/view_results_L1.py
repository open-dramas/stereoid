import xarray as xr 
import matplotlib.pyplot as plt
import numpy as np

import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.read_scenario_California as read_scenario_California
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.visualization.geo_plot as gplt

# Radar observables
nrcsData    = xr.open_dataset("/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_full_size_tops/L1b/NRCS_California_T01_cali_full_size_tops_350.nc", engine="netcdf4")
dopData     = xr.open_dataset("/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_full_size_tops/L1b/GDC_California_T01_cali_full_size_tops_350.nc")
imacsData   = xr.open_dataset("/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_full_size_tops/L1c/MACS_California_T01_cali_full_size_tops_350.nc")
cutoffData  = xr.open_dataset("/Users/pconroy/postdoc/projects/develop_swb/RESULTS/cali_full_size_tops/L1c/cut_off_California_T01_cali_full_size_tops_350.nc")

# Merge datasets to show its possible
# IMACS has different sampling so I keep it separate
data        = xr.merge([nrcsData,dopData])

# Modeled ocean state
#data = xr.open_dataset("/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/Scenarios/California/All_obs_California_R13_S01_400_05_model.nc")

lat_range = [data.lat.values[2:-2].min(), data.lat.values[2:-2].max()]
lon_range = [data.lon.values[2:-2].min(), data.lon.values[2:-2].max()]

# Plot NRCS
vmin = data['nrcs'].min()
vmax = data['nrcs'].max()

gplt.geoplot(data.sel(sat='S1',pol='M'), "nrcs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="NRCS S1 VV")

gplt.geoplot(data.sel(sat='HA',pol='M'), "nrcs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range, basedata=None,alpha=1,txt="NRCS HA M")

gplt.geoplot(data.sel(sat='HB',pol='M'), "nrcs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,basedata=None, alpha=1,txt="NRCS HB M")

# Plot Doppler
# vmin = data['dop'].min()
# vmax = data['dop'].max()
vmin=-40
vmax=40

gplt.geoplot(data.sel(sat='S1',pol='M'), "dop", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="Doppler S1 VV")

gplt.geoplot(data.sel(sat='HA',pol='M'), "dop", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="Doppler HA M")

gplt.geoplot(data.sel(sat='HB',pol='M'), "dop", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="Doppler HB M")

# Plot IMACS
vmin = imacsData['imacs'].min()
vmax = imacsData['imacs'].max()

gplt.geoplot(imacsData.sel(sat='S1',pol='M'), "imacs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="IMACS S1 VV")

gplt.geoplot(imacsData.sel(sat='HA',pol='M'), "imacs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="IMACS HA M")

gplt.geoplot(imacsData.sel(sat='HB',pol='M'), "imacs", cmap='RdBu_r', vmin=vmin, vmax=vmax, figsize=(5, 10),
             lat_range=lat_range, lon_range=lon_range,txt="IMACS HB M")