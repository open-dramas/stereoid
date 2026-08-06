import xarray as xr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ds = xr.open_dataset("combined_outputs.nc", chunks="auto")
ratio = (ds["dop_bragg_hh_me"] / ds["dop_bragg_vv_me"]).compute()

plt.figure(figsize=(7,5))
plt.hist2d(
    ds["inc"].values,
    ratio.values,
    bins=[100, 100],
)
plt.colorbar(label="Count")
plt.xlabel("Incidence angle (deg)")
plt.ylabel("HH/VV Doppler ratio")
plt.tight_layout()
plt.savefig("kr_density.png", dpi=300)