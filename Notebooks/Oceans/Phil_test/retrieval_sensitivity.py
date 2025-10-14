import os
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt

import stereoid.utils.tools as tools
import stereoid.oceans.run_scenario as run_scenario
import stereoid.oceans.scene_preparation.scene_tools as scene_tools

# Set parameter files
param_file_fwd  = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_cali_tops_full.cfg'
param_file_inv  = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params.cfg'

# Set parameter sweep (start, stop, step)
par_to_sweep    = 'weight_imacs'
par_range       = [0.8, 1, 0.2]
par_sweep       = tools.arange_phil(par_range[0], par_range[1], par_range[2])

# Use prior?
dir0    = False
norm0   = False

# Read parameter files
params_fwd      = run_scenario.read_fwd_config(param_file_fwd)
params_inv      = run_scenario.read_inv_config(param_file_inv)

setattr(params_inv,'dir0',dir0)
setattr(params_inv,'norm0',norm0)
setattr(params_inv,'inv_config_path',param_file_inv)

sizeaz          = getattr(params_fwd, 'sizeaz')
sizer           = getattr(params_fwd, 'sizer')
l1_resolution   = getattr(params_fwd, 'l1_resolution')
run_dir         = getattr(params_fwd, 'main_out')
scenario        = getattr(params_fwd, 'scenario')
spec_run        = getattr(params_fwd, 'spec_run')
run_name        = getattr(params_fwd, 'run_name')
dau             = getattr(params_fwd, 'dau')

# Read the input model data
model, _ = scene_tools.read_scene(params_fwd)

# Convert to xarray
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
        )
)

# Simulated L1 NRCS for nan masking
pattern     = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
nrcs_file   = f'NRCS_{pattern}.nc'
nrcs_path   = os.path.join(run_dir,'L1b',nrcs_file)
nrcsData    = xr.open_dataset(nrcs_path)

u10s_rmse   = np.zeros_like(par_sweep)
tsc_rmse    = np.zeros_like(par_sweep)

# Run sweep
for i in range(0,len(par_sweep)):
    setattr(params_inv,par_to_sweep,np.array([[par_sweep[i],0.,0.],[par_sweep[i],par_sweep[i],par_sweep[i]]]))
    
    print('_______________________________________')
    print(f'{i+1} of {len(par_sweep)}')
    print(f'{par_to_sweep} = {par_sweep[i]}')

    # Run inversion
    run_scenario.run_inversion(params_inv)

    # Load the results
    l2_file = f'L2_{scenario}_{spec_run}_{run_name}_{int(dau/1000)}.nc'
    l2Path  = os.path.join(run_dir,'L2',l2_file)
    l2Data  = xr.open_dataset(l2Path)
    l2Data.load()

    # Remove "estimates" where there should be nans
    nan_mask = 0 * nrcsData.nrcs.sel(sat='S1',pol='M').to_numpy() + 1

    l2Data['wnd_u'] = l2Data['wnd_u'] * nan_mask
    l2Data['wnd_v'] = l2Data['wnd_v'] * nan_mask
    l2Data['tsc_u'] = l2Data['tsc_u'] * nan_mask
    l2Data['tsc_u'] = l2Data['tsc_u'] * nan_mask

    # U10s error
    wnd_err_u       = l2Data.wnd_u - modelData.wnd_u
    wnd_err_v       = l2Data.wnd_v - modelData.wnd_v
    u10s_err        = np.stack([wnd_err_u, wnd_err_v], axis=-1)
    u10s_rmse[i]    = np.sqrt(np.nanmean(np.power(np.linalg.norm(u10s_err, axis=-1),2)))
    print(f'U10s RMSE = {u10s_rmse[i]:.3f} m/s')

    # TSC error
    tsc_err_u       = l2Data.tsc_u - modelData.tsc_u
    tsc_err_v       = l2Data.tsc_v - modelData.tsc_v
    tsc_err         = np.stack([tsc_err_u, tsc_err_v], axis=-1)
    tsc_rmse[i]     = np.sqrt(np.nanmean(np.power(np.linalg.norm(tsc_err, axis=-1),2)))
    print(f'TSC RMSE = {tsc_rmse[i]:.3f} m/s')
    l2Data.close()

plt.figure()
plt.plot(par_sweep,u10s_rmse)
plt.xlabel(f'{par_to_sweep} value')
plt.ylabel('U10s RMSE')

plt.figure()
plt.plot(par_sweep,tsc_rmse)
plt.xlabel(f'{par_to_sweep} value')
plt.ylabel('TSC RMSE')