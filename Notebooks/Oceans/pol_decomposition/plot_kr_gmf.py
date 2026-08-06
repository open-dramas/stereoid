#!/usr/bin/env python3

import xarray as xr
import numpy as np
import matplotlib

# Required for remote/headless servers
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import dask.array as da


# -----------------------------
# Input/output files
# -----------------------------

input_file = "combined_outputs.nc"
output_file = "dop_ratio_vs_inc_heatmap.png"


# -----------------------------
# Open dataset with dask chunks
# -----------------------------

print("Opening dataset...")

ds = xr.open_dataset(
    input_file,
    engine="h5netcdf",
    chunks="auto"
)

print(ds)


# -----------------------------
# Calculate HH/VV Doppler ratio
# -----------------------------

print("Calculating Doppler ratio...")

ratio = ds["dop_bragg_hh_me"]/ds["dop_bragg_vv_me"]


# -----------------------------
# Make incidence angle same shape
# -----------------------------

print("Broadcasting incidence angle...")

inc = xr.broadcast(ds["inc"],ratio)[0]


# -----------------------------
# Stack all samples
# -----------------------------

print("Stacking dimensions...")

sample_dims = ratio.dims
ratio = ratio.stack(samples=sample_dims)
inc = inc.stack(samples=sample_dims)


# -----------------------------
# Remove invalid values
# -----------------------------

print("Creating mask...")

mask = (da.isfinite(ratio.data) & da.isfinite(inc.data))
ratio_data = ratio.data[mask]
inc_data = inc.data[mask]


# -----------------------------
# Dask 2D histogram
# -----------------------------

print("Computing Dask histogram...")

# Choose plotting ranges
inc_range = [float(ds.inc.min()), float(ds.inc.max())]
ratio_range = [float(ratio.min().compute()), float(ratio.max().compute())]

# Stack x/y for histogramdd
samples = da.stack([inc_data, ratio_data], axis=1)
hist = da.histogramdd(samples, bins=[120, 120], range=[inc_range, ratio_range])[0]

# Compute only the final 120x120 histogram
hist = hist.compute()


# -----------------------------
# Plot heatmap
# -----------------------------

print("Plotting...")

inc_edges = np.linspace(inc_range[0], inc_range[1], 121)
ratio_edges = np.linspace(ratio_range[0], ratio_range[1], 121)

plt.figure(figsize=(8,6))
plt.pcolormesh(inc_edges, ratio_edges, hist.T, shading="auto")
plt.colorbar(label="Number of samples")
plt.xlabel("Incidence angle (deg)")
plt.ylabel("dop_bragg_hh_me / dop_bragg_vv_me")
plt.title("Doppler HH/VV ratio vs incidence angle")
plt.tight_layout()
plt.savefig(output_file,dpi=300,bbox_inches="tight")
plt.close()

print(f"Saved {output_file}")