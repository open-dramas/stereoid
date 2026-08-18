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
ds = xr.open_dataset(input_file,engine="h5netcdf",chunks="auto")
print(ds.sat.values)


# -----------------------------
# Histogram settings
# -----------------------------

nbins_inc = 100
nbins_ratio = 500

inc_range = (0.5, 0.85)
ratio_range = (0, 2)

inc_edges = np.linspace(inc_range[0],inc_range[1],nbins_inc + 1)
ratio_edges = np.linspace(ratio_range[0],ratio_range[1],nbins_ratio + 1)


# -----------------------------
# Create figure
# -----------------------------

fig, axes = plt.subplots(1, len(ds.sat), figsize=(18,5), sharey=True)

# Ensure axes is iterable
if len(ds.sat) == 1:
    axes = [axes]


# -----------------------------
# Loop over satellites
# -----------------------------

for ax, sat in zip(axes, ['HA','HB']):

    print(f"Processing {sat}...")

    # Select satellite
    ds_sat = ds.sel(sat=sat)

    # HH/VV Doppler ratio
    ratio = (ds_sat["dop_bragg_hh_me"]/ds_sat["dop_bragg_vv_me"])

    # Flatten point dimension
    ratio = ratio.data
    inc = ds["inc"].sel(sat='S1').data

    # Remove invalid values
    mask = (da.isfinite(inc) & da.isfinite(ratio))
    inc = inc[mask]
    ratio = ratio[mask]

    # Dask histogram
    H, xedges, yedges = da.histogram2d(inc, ratio, bins=(inc_edges, ratio_edges))
    H = H.compute()

    # Plot
    pcm = ax.pcolormesh(xedges, yedges, H.T,shading="auto")
    
    
    # -----------------------------------------------------
    # Fit function to data
    # x = inc
    # y = ratio
    #
    # Calculate quantities needed for least-squares fit
    #
    # m = [N sum(xy) - sum(x)sum(y)]
    #     --------------------------------
    #     [N sum(x²) - (sum(x))²]
    #
    # b = mean(y) - m mean(x)
    # -----------------------------------------------------

    n = da.sum(da.ones_like(inc))

    sum_x = da.sum(inc)
    sum_y = da.sum(ratio)

    sum_x2 = da.sum(inc * inc)
    sum_xy = da.sum(inc * ratio)

    # Compute the small scalar quantities
    (n, sum_x,sum_y,sum_x2,sum_xy) = da.compute(n,sum_x,sum_y,sum_x2,sum_xy)

    # Linear regression coefficients
    denominator = (n * sum_x2 - sum_x ** 2)
    m = (n * sum_xy - sum_x * sum_y) / denominator
    b = (sum_y - m * sum_x) / n

    print(f"{sat}: "f"k_r = {m:.6f} * inc + {b:.6f}")
    
    # Plot fitted line
    x_fit = np.linspace(inc_range[0], inc_range[1], 200)
    y_fit = (m * x_fit + b)

    ax.plot(x_fit, y_fit, linewidth=2,
        label=(
            f"Fit: $k_r={m:.3f}\\,inc{b:+.3f}$\n"
            f"$R^2={r2:.3f}$"
        )
    )



# Finalize figure
axes[0].set_ylabel("k_r")
fig.colorbar(pcm, ax=axes, label="Count", shrink=0.8)
fig.suptitle("Doppler HH/VV ratio vs incidence angle")
plt.tight_layout()
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {output_file}")