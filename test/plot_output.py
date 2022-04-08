import pickle
import argparse
import os
import sys
from typing import Optional

from matplotlib import pyplot


LPLOT = ["nrcs", "dop"]  # , 'cov']
LSAT = ["S1", "HA", "HB"]
VMIN = {"nrcs": 0, "dop": -2, "cov": 5}
VMAX = {"nrcs": 10, "dop": 2, "cov": -5}
MPLOT = ["tsc_u", "tsc_v", "wnd_u", "wnd_v", "sst"]


def load_data(sfile: str):
    basename = os.path.basename(sfile)
    bname, ext = os.path.splitext(basename)
    if ext == "nc":
        print("netcdf support not implemented yet")
        sys.exit(1)
    else:
        with open(sfile, "rb") as f:
            dic = pickle.load(f)
        dic["bname"] = bname
    return dic


def plot_output(
    sfile: str,
    output_dir: str,
    list_plot: list,
    dmin: Optional[dict] = None,
    dmax: Optional[dict] = None,
):
    dic = load_data(sfile)
    lon = dic["model"]["lon"]
    lat = dic["model"]["lat"]
    for key in list_plot:
        fig, ax = pyplot.subplots(2, 3, figsize=(20, 10))
        fig.suptitle(f"{key}")
        _min = None
        _max = None
        if dmin is not None:
            _min = dmin[key]
        if dmax is not None:
            _max = dmax[key]
        for i, isat in enumerate(LSAT):
            if isat == "incidence":
                continue
            pol = list(dic[key][isat].keys())
            if "incidence" in pol:
                pol.remove("incidence")
            for j, ipol in enumerate(pol):
                C = ax[j][i].pcolormesh(
                    lon, lat, dic[key][isat][ipol], vmin=_min, vmax=_max
                )
                ax[j][i].set_title(f"{isat} {ipol}")
                pyplot.colorbar(C, ax=ax[j][i])
        # fig.subplots_adjust(right=0.8)
        # cbar_ax = fig.add_axes([0.85, 0.15, 0.05, 0.7])
        # fig.colorbar(C, cax=cbar_ax)
        pyplot.savefig(os.path.join(output_dir, f'{key}_{dic["bname"]}.png'))


def plot_model(
    sfile: str,
    output_dir: str,
    list_plot: list,
    dmin: Optional[dict] = None,
    dmax: Optional[dict] = None,
):
    dic = load_data(sfile)
    lon = dic["model"]["lon"]
    lat = dic["model"]["lat"]
    ni = 2
    nj = 3
    fig, ax = pyplot.subplots(ni, nj, figsize=(20, 10))
    for count, key in enumerate(list_plot):
        fig.suptitle("Model")
        _min = None
        _max = None
        if dmin is not None:
            _min = dmin[key]
        if dmax is not None:
            _max = dmax[key]
        i = count % nj
        j = int(count / nj)
        C = ax[j][i].pcolormesh(lon, lat, dic["model"][key], vmin=_min, vmax=_max)
        ax[j][i].set_title(key)
        pyplot.colorbar(C, ax=ax[j][i])

    pyplot.savefig(os.path.join(output_dir, f'model_{dic["bname"]}.png'))


if __name__ == "__main__":
    import stereoid.utils.tools as tools

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "params_file",
        nargs="?",
        type=str,
        default=None,
        help="Path of the parameters file",
    )
    args = parser.parse_args()
    if args.params_file is None:
        print("Please specify a parameter file")
        sys.exit(1)
    p = tools.load_python_file(args.params_file)
    test_dir = p.resdir / "swb_tests"
    os.mkdir(test_dir, exist_ok=True)
    print(f"Saving figures in {test_dir}.")
    plot_output(f"{p.obs_file}.pyo", test_dir, LPLOT)
    plot_model(f"{p.obs_file}.pyo", test_dir, MPLOT)
