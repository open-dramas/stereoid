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

    # Find files
    scene_files = sorted(glob.glob(scene_pattern))
    sim_files   = sorted(glob.glob(sim_pattern))

    print("Scene files found:", len(scene_files))
    print("Simulation files found:", len(sim_files))

    if len(scene_files) != len(sim_files):
        raise RuntimeError('Different number of scene and simulation files found!')

    all_ds = []

    for i, scene_file in enumerate(scene_files):
        print(f"Processing file {scene_file} ({i+1}/{len(scene_files)})")

        # Open metadata lazily
        ds_scene = xr.open_dataset(scene_file, chunks={})

        # Flatten all dimensions except independent coordinates
        # independent_dims = fetch, inc, polarization
        independent_dims = ('fetch','inc','sat','pol')

        dims_to_stack = tuple(d for d in ds_scene.sizes.keys() if d not in independent_dims)
        ds_scene_flat = ds_scene[['wnd_u','wnd_v']].stack(point_local=dims_to_stack)

        # Open backscatter file
        ds_sim = xr.open_dataset(sim_files[i], chunks={})
        dims_to_stack_sim = tuple(d for d in ds_sim.sizes.keys() if d not in independent_dims)
        ds_nrcs_flat = ds_sim[['nrcs','fetch','inc','sat','pol']].stack(point_local=dims_to_stack_sim)

        # Merge metadata and backscatter
        ds_combined = xr.merge([ds_scene_flat, ds_nrcs_flat],compat='no_conflicts')

        # Add a file dimension to differentiate files
        ds_combined = ds_combined.expand_dims(file=[i])
        all_ds.append(ds_combined)

    # Concatenate all files along the file dimension
    combined = xr.concat(all_ds, dim='file')

    # Flatten file + point_local into single 'point' dimension
    combined = combined.stack(point=('file','point_local'))

    # Drop intermediate dimensions
    combined = combined.drop_vars(['file','point_local'], errors='ignore')

    # Save lazily to NetCDF
    combined.to_netcdf(output_file)
    print(f"Saved flat combined dataset to {output_file}")

    return combined

combine_flat_xarray(scene_pattern, nrcs_pattern, output_file)