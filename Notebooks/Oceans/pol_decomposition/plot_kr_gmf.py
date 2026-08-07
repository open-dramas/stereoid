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

ratio = (ds["dop_bragg_hh_me"] / ds["dop_bragg_vv_me"]).data.ravel()
inc = ds["inc"].data.ravel()

# -----------------------------
# Dask 2D histogram
# -----------------------------

print("Computing Dask histogram...")
H, xedges, yedges = da.histogram2d(inc, ratio, bins=(120, 120), range=((0.6, 0.9), (-10, 10)))
H = H.compute()


# -----------------------------
# Plot heatmap
# -----------------------------

print("Plotting...")

plt.figure(figsize=(8,6))

plt.pcolormesh(
    xedges,
    yedges,
    H.T,
    shading="auto",
    cmap="viridis"
)

plt.colorbar(label="Count")
plt.xlabel("Incidence angle (deg)")
plt.ylabel("HH/VV Doppler ratio")
plt.tight_layout()
plt.savefig("kr_heatmap.png", dpi=300)

print(f"Saved {output_file}")