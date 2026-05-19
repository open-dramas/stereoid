# Copy of read_mass_proc_results.py for local testing

import xarray as xr
import glob
import os

# Root dir path
path_str        = '/Users/pconroy/postdoc/projects/mediteranean/mass_proc_res'
product         = 'NRCS'
# product         = 'GDC'

# Scene file pattern
scene_pattern   = os.path.join(path_str,'*/input_scene/*.nc')

# Simulation file pattern
nrcs_pattern    = os.path.join(path_str,f"*/L1b/{product}_*.nc")

# Output file
output_file     = os.path.join(path_str, f'combined_outputs_{product}.nc')


def combine_flat_xarray(scene_pattern, sim_pattern, output_file, product):
    """
    Combine input scene and simulation output NetCDF files into a flat xarray Dataset
    indexed along a single 'point' dimension. Keeps fetch, inc, pol and sat as separate coordinates.
    """

    # --- Map product names to variables in dataset ---
    prod_map = {
        'NRCS': 'nrcs',
        'GDC': 'dop',
    }
    print(f'Combing all {product} results')

    # --- Find files ---
    scene_files = sorted(glob.glob(scene_pattern))
    sim_files   = sorted(glob.glob(sim_pattern))

    print(f"Found {len(scene_files)} scene files")
    print(f"Found {len(sim_files)} sim files")

    # --- Map run directory -> files ---
    scene_dict = {}
    for f in scene_files:
        run_dir = os.path.dirname(os.path.dirname(f))  # results/run_name
        scene_dict.setdefault(run_dir, []).append(f)

    sim_dict = {}
    for f in sim_files:
        run_dir = os.path.dirname(os.path.dirname(f))
        sim_dict.setdefault(run_dir, []).append(f)

    # --- Only process runs present in both scene and sim ---
    common_runs = set(scene_dict.keys()) & set(sim_dict.keys())
    if not common_runs:
        raise RuntimeError("No matching runs found between scene and sim files!")

    all_ds = []

    file_counter = 0
    n_files = len(common_runs)

    for run in sorted(common_runs):
        file_counter += 1
        scene_file = scene_dict[run][0]
        sim_file   = sim_dict[run][0]
        
        print(f"Processing run: {run} ({file_counter}/{n_files})")
        run_scene_files = sorted(scene_dict[run])
        run_sim_files   = sorted(sim_dict[run])

        if len(run_scene_files) != len(run_sim_files):
            raise RuntimeError(f"Number of scene and sim files differs in run {run}")

        # --- Open datasets lazily with engine specified ---
        ds_scene = xr.open_dataset(scene_file, chunks={}, engine='netcdf4')[['wnd_u','wnd_v']]
        ds_sim   = xr.open_dataset(sim_file, chunks={}, engine='netcdf4')[[prod_map[product],'fetch','inc','sat','pol']]

        # --- Merge scene and sim ---
        if 'bist_ang' in ds_sim:
            ds_sim = ds_sim.drop_vars('bist_ang')
        if 't_az' in ds_sim:
            ds_sim = ds_sim.drop_vars('t_az')
        if 'latitude' in ds_sim:
            ds_sim = ds_sim.drop_vars('latitude')
        if 'longitude' in ds_sim:
            ds_sim = ds_sim.drop_vars('longitude')
        if 'phi_r' in ds_sim:
            ds_sim = ds_sim.drop_vars('phi_r')
        if 'phi_s' in ds_sim:
            ds_sim = ds_sim.drop_vars('phi_s')
        if 'phi_s_me' in ds_sim:
            ds_sim = ds_sim.drop_vars('phi_s_me')
            
        if 'latitude' in ds_scene:
            ds_scene = ds_scene.drop_vars('latitude')
        if 'longitude' in ds_scene:
            ds_scene = ds_scene.drop_vars('longitude')
        if 'phi_r' in ds_scene:
            ds_scene = ds_scene.drop_vars('phi_r')
            
        ds_combined = xr.merge([ds_scene, ds_sim], join='outer')

        # --- Add a file dimension ---
        ds_combined = ds_combined.expand_dims(file=[file_counter])
        all_ds.append(ds_combined)

    # --- Concatenate all runs along file dimension ---
    combined = xr.concat(all_ds, dim='file', join='outer', coords='different')

    # --- Identify dimensions to stack (everything except independent coords) ---
    independent_dims = ('fetch','inc','sat','pol')
    dims_to_stack = tuple(d for d in combined.sizes.keys() if d not in independent_dims)

    # --- Final stack to create flat 'point' dimension ---
    combined = combined.stack(point=dims_to_stack)

    # --- Drop temporary dimensions ---
    combined = combined.drop_vars(['file','az','grg'], errors='ignore')

    # --- Save lazily to NetCDF ---
    combined.to_netcdf(output_file, engine='netcdf4')
    print(f"Saved flat combined dataset to {output_file}")

    return combined


combine_flat_xarray(scene_pattern, nrcs_pattern, output_file, product)