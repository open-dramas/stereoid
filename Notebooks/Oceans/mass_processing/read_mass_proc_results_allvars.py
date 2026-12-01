import xarray as xr
import glob
import os
from typing import cast
from dask.diagnostics.progress import ProgressBar

def run_combine():
    
    # Root dir path
    path_str        = "/project/harmony/Share/med"
    # path_str        = "/Users/pconroy/postdoc/projects/develop_swb"

    # Scene file pattern
    scene_pattern   = os.path.join(path_str,"RESULTS/*/input_scene/*.nc")

    # Simulation file pattern
    l1_pattern      = os.path.join(path_str,f"RESULTS/*/intermediate/intermediate_vars_nonoise_*.nc")

    # Output file
    output_file     = os.path.join(path_str,f'combined_outputs.nc')
    
    combine_flat_xarray(scene_pattern, l1_pattern, output_file)


def combine_flat_xarray(scene_pattern, sim_pattern, output_file):

    print("Finding scene files...", flush=True)
    scene_files = sorted(glob.glob(scene_pattern))
    print(f"Found {len(scene_files)} scene files", flush=True)

    print("Finding sim files...", flush=True)
    sim_files = sorted(glob.glob(sim_pattern))
    print(f"Found {len(sim_files)} sim files", flush=True)

    scene_dict = {}
    for f in scene_files:
        run_dir = os.path.dirname(os.path.dirname(f))
        scene_dict.setdefault(run_dir, []).append(f)

    sim_dict = {}
    for f in sim_files:
        run_dir = os.path.dirname(os.path.dirname(f))
        sim_dict.setdefault(run_dir, []).append(f)

    common_runs = set(scene_dict.keys()) & set(sim_dict.keys())

    all_ds = []

    for i, run in enumerate(sorted(common_runs), start=1):

        scene_file = scene_dict[run][0]
        sim_file   = sim_dict[run][0]

        print(f"Processing {i}/{len(common_runs)}", flush=True)

        drop_vars = [
            'bist_ang',
            't_az',
            'latitude',
            'longitude',
            'phi_r',
            'phi_s',
            'phi_s_me'
        ]
        ds_scene = xr.open_dataset(scene_file, engine='h5netcdf', chunks="auto")[['wnd_u','wnd_v']]
        ds_scene = ds_scene.drop_vars(drop_vars, errors='ignore')
        ascending = ds_scene.attrs.get('ascending', None)
        
        vars_to_keep = [
            'nrcs',
            'nrcs_bragg',
            'nrcs_bragg_me',
            'nrcs_wb',
            'cov_r',
            # 'cov_i',
            'dop',
            'dop_vel_bragg_hh_me',
            'dop_vel_bragg_vv_me',
            'dop_vel_wb_me',
            'wave_dop',
            # 'xdop',
            # 'q',
            'fetch',
            # 'Hs',
            'inc'
        ]
        ds_sim = xr.open_dataset(sim_file, engine='h5netcdf', chunks="auto")[vars_to_keep]
        vars_present = [v for v in vars_to_keep if v in ds_sim]
        ds_sim = ds_sim[vars_present]
        
        ds_combined = xr.merge([ds_scene, ds_sim],join='outer')
        ds_combined = ds_combined.expand_dims(file=[i])
        ds_combined['ascending'] = xr.DataArray([ascending], dims='file')

        all_ds.append(ds_combined)

    combined = xr.concat(all_ds, dim='file', join='outer', coords='minimal', compat='override')
    wnd_u = cast(xr.DataArray, combined['wnd_u'])
    combined['ascending'] = combined['ascending'].broadcast_like(wnd_u)
    independent_dims = ('fetch','inc','sat','pol')

    dims_to_stack = tuple(
        d for d in combined.sizes
        if d not in independent_dims
    )

    combined = combined.stack(point=dims_to_stack)
    combined = combined.dropna(dim='point', subset=['wnd_u', 'wnd_v'])

    # CRITICAL
    combined = combined.chunk({'point': 1_000_000})
    combined = combined.drop_vars(['file','az','grg'], errors='ignore')

    delayed = combined.to_netcdf(output_file, engine='h5netcdf',compute=False)

    with ProgressBar():
        delayed.compute()

    print(f"Saved flat combined dataset to {output_file}")

if __name__ == "__main__":
    
    run_combine()