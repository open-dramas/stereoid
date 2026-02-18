import numpy as np
import xarray as xr
import glob
import os
# xr.set_options(use_new_merge_and_concat_compat=True)

# Root dir path
path_str        = "/project/harmony/Share/med"

# Scene files
scene_pattern   = os.path.join(path_str,"RESULTS/*/input_scene/*.nc")

# Backscatter files
nrcs_pattern    = os.path.join(path_str,"RESULTS/*/L1b/NRCS_*.nc")

# Output file
output_file     = os.path.join(path_str, f'combined_outputs_nrcs_jan.nc')


def combine_flat_xarray(scene_pattern, sim_pattern, output_file="combined_flat.nc"):
    """
    Combine metadata and backscatter NetCDF files into a flat xarray Dataset
    indexed along a single 'point' dimension. Keeps fetch, inc, polarization as separate coordinates.
    Fully lazy with Dask, no pandas used.
    """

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

    for run in sorted(common_runs):
        print(f"Processing run: {run}")
        run_scene_files = sorted(scene_dict[run])
        run_sim_files   = sorted(sim_dict[run])

        if len(run_scene_files) != len(run_sim_files):
            raise RuntimeError(f"Number of scene and sim files differs in run {run}")

        # --- Merge files in this run ---
        for i, (scene_file, sim_file) in enumerate(zip(run_scene_files, run_sim_files)):
            print(f"  Processing file {i+1}/{len(run_scene_files)}")

            # Open files lazily
            ds_scene = xr.open_dataset(scene_file, chunks={})
            ds_sim   = xr.open_dataset(sim_file, chunks={})

            # Independent coordinates
            indep_dims = ('fetch','inc','sat','pol')

            # --- Determine dims to stack (grid dims only) ---
            dims_to_stack_scene = tuple(d for d in ds_scene.sizes.keys() if d not in indep_dims)
            dims_to_stack_sim   = tuple(d for d in ds_sim.sizes.keys() if d not in indep_dims)

            # Flatten grid dims only
            ds_scene_flat = ds_scene[['wnd_u','wnd_v']].stack(point_local=dims_to_stack_scene)
            ds_sim_flat   = ds_sim[['nrcs','fetch','inc','sat','pol']].stack(point_local=dims_to_stack_sim)

            # Merge scene + sim; avoid future warnings
            ds_combined = xr.merge([ds_scene_flat, ds_sim_flat], compat='no_conflicts', join='outer')

            # --- Add file dimension ---
            ds_combined = ds_combined.expand_dims(file=[i])
            all_ds.append(ds_combined)

    # --- Concatenate all runs/files ---
    combined = xr.concat(all_ds, dim='file')

    # --- Collapse file + point_local into a single flat 'point' dimension ---
    combined = combined.stack(point=('file','point_local'))
    combined = combined.drop_vars(['file','point_local'], errors='ignore')

    # --- Save lazily ---
    combined.to_netcdf(output_file)
    print(f"Saved flat combined dataset to {output_file}")

    return combined

combine_flat_xarray(scene_pattern, nrcs_pattern, output_file)