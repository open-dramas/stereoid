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

    file_counter = 0
    n_files = len(common_runs)

    for run in sorted(common_runs):
        file_counter += 1
        print(f"Processing run: {run} ({file_counter}/{n_files})")
        run_scene_files = sorted(scene_dict[run])
        run_sim_files   = sorted(sim_dict[run])

        if len(run_scene_files) != len(run_sim_files):
            raise RuntimeError(f"Number of scene and sim files differs in run {run}")

        # --- Merge files in this run ---
        for i, (scene_file, sim_file) in enumerate(zip(run_scene_files, run_sim_files)):

            # --- Open files lazily ---
            ds_scene = xr.open_dataset(scene_file, chunks={})[['wnd_u','wnd_v']]
            ds_sim   = xr.open_dataset(sim_file, chunks={})[['nrcs','fetch','inc','pol']]

            # --- Merge first (avoids multi-index issue) ---
            ds_combined = xr.merge([ds_scene, ds_sim], compat='no_conflicts', join='outer')

            # --- Stack only the grid dimensions (exclude independent coords) ---
            independent_dims = ('fetch','inc','sat','pol')
            dims_to_stack = tuple(d for d in ds_combined.sizes.keys() if d not in independent_dims)
            ds_combined = ds_combined.stack(point_local=dims_to_stack)

            # --- Add file dimension ---
            ds_combined = ds_combined.expand_dims(file=[file_counter])
            all_ds.append(ds_combined)

    # --- Concatenate all files along the file dimension ---
    combined = xr.concat(all_ds, dim='file')

    # --- Collapse file + point_local into a single flat 'point' dimension ---
    combined = combined.stack(point=('file','point_local'))

    # --- Clean up intermediate variables ---
    combined = combined.drop_vars(['file','point_local'], errors='ignore')

    # --- Save lazily ---
    combined.to_netcdf(output_file)
    print(f"Saved flat combined dataset to {output_file}")

    return combined

combine_flat_xarray(scene_pattern, nrcs_pattern, output_file)