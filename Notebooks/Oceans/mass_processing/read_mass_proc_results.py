import os
from pathlib import Path
import re
import numpy as np
import xarray as xr

# --------------------------------------------------
# USER CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path("/project/harmony/Share/med/RESULTS")
# ROOT_DIR = Path("/Users/pconroy/postdoc/projects/develop_swb/RESULTS")

INPUT_SUBDIR = 'input_scene'
OUTPUT_SUBDIR = 'L1b'

INPUT_REGEX  = re.compile(r"^input_scene.nc$")
OUTPUT_REGEX = re.compile(r"^NRCS_(.+)\.nc$")

sat = 'S1'
pol = 'M'

# Variables in INPUT file (axes)
INPUT_VARS = {
    # "sat": "sat",
    # "pol": "pol",
    "wnd_u": "wnd_u",
    "wnd_v": "wnd_v",
    "inc": "incidence",
    # "fetch": "fetch",
}

# Variable in OUTPUT file (binned quantity)
OUTPUT_VARS = {
    "nrcs": "nrcs"
}

# Histogram bins
BINS = {
    # "sat": [0,1,2],
    # "pol": [0,1],
    "wnd_u": np.linspace(-20, 20, 201),
    "wnd_v": np.linspace(-20, 20, 201),
    "inc": np.linspace(31*np.pi/180, 50.59*np.pi/180, 41),
    # "fetch": 10**np.linspace(np.log10(1), np.log10(2000), 10),   # output variable bins
    "nrcs": np.linspace(-25,-5,250)
}

# --------------------------------------------------
# DISCOVER AND PAIR FILES
# --------------------------------------------------

def find_file_pairs(root: Path):
    for case_dir in root.iterdir():
        if not case_dir.is_dir():
            continue

        in_dir  = case_dir / INPUT_SUBDIR
        out_dir = case_dir / OUTPUT_SUBDIR

        if not in_dir.exists() or not out_dir.exists():
            continue

        input_files  = [p for p in in_dir.glob("*.nc") if INPUT_REGEX.match(p.name)]
        output_files = [p for p in out_dir.glob("*.nc") if OUTPUT_REGEX.match(p.name)]

        if len(input_files) != 1 or len(output_files) != 1:
            raise RuntimeError(
                f"{case_dir.name}: expected 1 input and 1 output file, "
                f"found {len(input_files)} input(s), {len(output_files)} output(s)"
            )

        yield input_files[0], output_files[0], case_dir.name




# --------------------------------------------------
# MAIN PROCESSING
# --------------------------------------------------

hist = np.zeros(
    (
        len(BINS["wnd_u"]) - 1,
        len(BINS["wnd_v"]) - 1,
        len(BINS["inc"]) - 1,
        # len(BINS["fetch"]) - 1,
        len(BINS["nrcs"]) - 1,
    ),
    dtype=np.int64,
)

for input_file, output_file, key in find_file_pairs(ROOT_DIR):
    print(f"Processing run: {key}")

    with xr.open_dataset(input_file) as ds_in, xr.open_dataset(output_file) as ds_out:

        # Extract input variables
        wnd_u = ds_in["wnd_u"].values
        wnd_v = ds_in["wnd_v"].values
        inc = ds_out["inc"].sel(sat='S1').values
        # fetch = ds_out[INPUT_VARS["fetch"]].values

        # Extract output variable(s)
        nrcs = 10*np.log10(ds_out["nrcs"].sel(sat=sat,pol=pol).values)

        # Broadcast to common shape if needed
        wnd_u, wnd_v, inc, nrcs = np.broadcast_arrays(wnd_u, wnd_v, inc, nrcs)

        # Flatten
        wnd_u = wnd_u.ravel()
        wnd_v = wnd_v.ravel()
        inc = inc.ravel()
        nrcs = nrcs.ravel()

        # Mask invalid data
        mask = (
            np.isfinite(wnd_u)
            & np.isfinite(wnd_v)
            & np.isfinite(inc)
            & np.isfinite(nrcs)
        )

        samples = np.vstack((wnd_u[mask], wnd_v[mask], inc[mask], nrcs[mask])).T

        hist, _ = np.histogramdd(
            samples,
            bins=(
                BINS["wnd_u"],
                BINS["wnd_v"],
                BINS["inc"],
                BINS["nrcs"],
            ),
        )

        hist += hist.astype(np.int64)

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

print("Results histogram complete")
print("Shape:", hist.shape)
print("Total samples:", hist.sum())

ds_hist = xr.Dataset(
    data_vars={
        "histogram": (("wnd_u", "wnd_v", "inc", "nrcs"), hist)
    },
    coords={
        "wnd_u": BINS["wnd_u"][0:-1],
        "wnd_v": BINS["wnd_v"][0:-1],
        "inc": BINS["inc"][0:-1],
        "nrcs": BINS["nrcs"][0:-1],
    },
    attrs={
        "title": "NRCS joint histogram",
        "created_by": "Harmony Scientific Workbench (SWB)",
    },
)

ds_hist.to_netcdf(os.path.join(ROOT_DIR,f'nrcs_result_histogram_{sat}_{pol}.nc'))