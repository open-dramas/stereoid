#!/usr/bin/env python3

import xarray as xr
import dask.array as da
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


# -----------------------------
# Files
# -----------------------------

input_file = "combined_outputs.nc"
output_file = "kr_vs_inc.png"


# -----------------------------
# Open dataset
# -----------------------------

print("Opening dataset...")

ds = xr.open_dataset(
    input_file,
    engine="h5netcdf",
    chunks="auto"
)

print(ds.sat.values)


# -----------------------------
# Histogram settings
# -----------------------------

nbins_inc = 120
nbins_ratio = 120

inc_range = (0.6, 0.9)
ratio_range = (-10, 10)

inc_edges = np.linspace(
    inc_range[0],
    inc_range[1],
    nbins_inc + 1
)

ratio_edges = np.linspace(
    ratio_range[0],
    ratio_range[1],
    nbins_ratio + 1
)


# -----------------------------
# Create figure
# -----------------------------

fig, axes = plt.subplots(
    1,
    len(ds.sat),
    figsize=(18, 5),
    sharey=True
)


# Ensure axes is iterable
if len(ds.sat) == 1:
    axes = [axes]


# -----------------------------
# Loop over satellites
# -----------------------------

for ax, sat in zip(axes, ds.sat.values):

    print(f"Processing {sat}...")

    # Select satellite
    ds_sat = ds.sel(sat=sat)

    # HH/VV Doppler ratio
    ratio = (
        ds_sat["dop_bragg_hh_me"]
        /
        ds_sat["dop_bragg_vv_me"]
    )

    # Flatten point dimension
    inc = ds_sat["inc"].data
    ratio = ratio.data


    # Remove invalid values
    mask = (
        da.isfinite(inc)
        &
        da.isfinite(ratio)
    )

    inc = inc[mask]
    ratio = ratio[mask]


    # Dask histogram
    H = da.histogram2d(
        inc,
        ratio,
        bins=(
            inc_edges,
            ratio_edges
        )
    )

    H = H.compute()


    # Plot
    pcm = ax.pcolormesh(
        inc_edges,
        ratio_edges,
        H.T,
        shading="auto"
    )

    ax.set_title(str(sat))
    ax.set_xlabel("Incidence angle")

    ax.grid(False)


axes[0].set_ylabel(
    "k_r"
)


fig.colorbar(
    pcm,
    ax=axes,
    label="Count",
    shrink=0.8
)


fig.suptitle(
    "Doppler HH/VV ratio vs incidence angle"
)

plt.tight_layout()

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"Saved {output_file}")