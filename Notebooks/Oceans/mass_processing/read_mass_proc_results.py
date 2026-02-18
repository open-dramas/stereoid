import numpy as np
import xarray as xr
import glob
import os

# Select sat and pol
sat = 'S1'
pol = 'M'

# Root dir path
path_str        = "/project/harmony/Share/med"

# Scene files
scene_pattern   = os.path.join(path_str,"RESULTS/*/input_scene/*.nc")

# Backscatter files
nrcs_pattern    = os.path.join(path_str,"RESULTS/*/L1b/NRCS_*.nc")

# Output file
output_file     = os.path.join(path_str, f'combined_outputs_nrcs_{sat}_{pol}_jan.nc')

def combine_flat_xarray(scene_pattern, sim_pattern, output_file, sat, pol):
    """
    Combine metadata and backscatter NetCDF files into a flat xarray Dataset
    indexed along a 'point' dimension. Fully lazy with Dask, no pandas used.
    
    Parameters
    ----------
    meta_pattern : str
        Glob pattern for metadata files (wind_u, wind_v, fetch, incidence)
    backscatter_pattern : str
        Glob pattern for backscatter files
    output_file : str
        Path to save combined NetCDF
    """
    
    scene_files = sorted(glob.glob(scene_pattern))
    sim_files   = sorted(glob.glob(sim_pattern))

    print("Scene files found:", len(scene_files))
    print("Simulation files found:", len(sim_files))

    if len(scene_files) != len(sim_files):
        raise RuntimeError('Different number of scene and simulation files found!')

    all_ds = []

    for i, scene_file in enumerate(scene_files):
        print(f"Processing file {i+1}/{len(scene_files)}")

        ds_scene = xr.open_dataset(scene_file, chunks={})
        # Flatten along all dimensions
        ds_scene_flat = ds_scene[['wnd_u','wnd_v']].stack(point_local=tuple(ds_scene.dims.keys()))

        if i < len(sim_files):
            ds_nrcs = xr.open_dataset(sim_files[i], chunks={}).sel(sat=sat,pol=pol)
            ds_nrcs_flat = ds_nrcs[['nrcs','fetch','inc']].stack(point_local=tuple(ds_nrcs.dims.keys()))
            ds_combined = xr.merge([ds_scene_flat, ds_nrcs_flat])
        else:
            ds_combined = ds_scene_flat
            ds_combined['nrcs'] = xr.full_like(ds_scene_flat['wind_u'], np.nan)

        ds_combined = ds_combined.expand_dims(file=[i])
        all_ds.append(ds_combined)

    combined = xr.concat(all_ds, dim='file')
    combined = combined.stack(point=('file','point_local'))
    combined = combined.drop_vars(['file','point_local'], errors='ignore')

    combined.to_netcdf(output_file)
    print(f"Saved flat combined dataset to {output_file}")

    return combined



combine_flat_xarray(scene_pattern, nrcs_pattern, output_file, sat=sat, pol=pol)