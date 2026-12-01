import xarray as xr
import dask.array as da
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -----------------------------
# Files
# -----------------------------

# input_file = "combined_outputs.nc"
input_file = '/Users/pconroy/postdoc/projects/mediteranean/combined_outputs/combined_outputs.nc'
output_file = '/Users/pconroy/postdoc/projects/mediteranean/combined_outputs/kr_vs_inc.png'


# -----------------------------
# Open dataset
# -----------------------------

print("Opening dataset...")
ds = xr.open_dataset(input_file,engine="h5netcdf",chunks="auto")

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
    ratio = (ds_sat["dop_vel_bragg_hh_me"]/ds_sat["dop_vel_bragg_vv_me"])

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
    
    # Linear regression based on histogram output
    # Histogram bin centres
    inc_centres = (xedges[:-1] + xedges[1:]) / 2
    ratio_centres = (yedges[:-1] + yedges[1:]) / 2

    # Number of observations in each incidence bin
    inc_counts = H.sum(axis=1)
    valid = inc_counts > 0

    # Count-weighted sum of ratio in each incidence bin
    ratio_sum = (H * ratio_centres[np.newaxis, :]).sum(axis=1)
    inc_centres = (xedges[:-1] + xedges[1:]) / 2
    ratio_centres = (yedges[:-1] + yedges[1:]) / 2
    
    ratio_sum = (H * ratio_centres[np.newaxis, :]).sum(axis=1)
    mean_ratio = np.full(len(inc_centres), np.nan)
    mean_ratio[valid] = ratio_sum[valid] / inc_counts[valid]
    sqr_dev = (ratio_centres[np.newaxis, :] - mean_ratio[:, np.newaxis]) ** 2
    variance = (H * sqr_dev).sum(axis=1) / inc_counts
    std_ratio = np.sqrt(variance[valid])

    mode_indices = np.argmax(H, axis=1)
    mode_ratio = ratio_centres[mode_indices]

    x_fit = inc_centres[valid]
    y_fit = mode_ratio[valid]
    m_kr, b_kr = np.polyfit(np.cos(x_fit), y_fit, 1, w=1/std_ratio)
    
    print(f'y = {m_kr:2.3f}x + {b_kr:2.3f}')


    # Plot fitted line
    x_hat = np.linspace(inc_range[0], inc_range[1], 200)
    y_hat = m_kr * np.cos(x_hat) + b_kr
    y_hat_nb = 1.175*x_hat + 0.688
    ax.plot(x_fit, y_fit, "o", markersize=4, label="Histogram mean")
    ax.plot(x_hat, y_hat, 'r--', linewidth=2, label="Fit")
    ax.plot(x_hat, y_hat_nb, 'g--', linewidth=2, label="Fit")



# Finalize figure
axes[0].set_ylabel("k_r")
fig.colorbar(pcm, ax=axes, label="Count", shrink=0.8)
fig.suptitle("Doppler HH/VV ratio vs incidence angle")
plt.tight_layout()
plt.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {output_file}")