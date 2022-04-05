import os
import logging
from collections import namedtuple
from typing import Sequence

import numpy
import scipy
from drama.geo.bistatic_pol import CompanionPolarizations
from stereoid.oceans import ObsGeo

# wavespectra is an optional package
try:
    import wavespectra
    has_wavespectra = True
except ModuleNotFoundError:
    has_pydap = False

import stereoid.sar_performance as sar_perf

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])


def build_geometry(par_geometry, incident, dau=300e3):
    """
    Compute geometry and performance.
    """

    # Geometry and Performance
    # TODO: see notes in ObsGeo, this needs to be
    # initialized with CompanionPolarizations, and we need two instances
    # since the geometry for the two Harmonies is not symmetric
    # AT: REVIEW
    cp_concordia = CompanionPolarizations(
        par_file=par_geometry, companion_delay=-dau / 7.4e3
    )
    cp_discordia = CompanionPolarizations(
        par_file=par_geometry, companion_delay=dau / 7.4e3
    )
    # a hack to get the spectral support for S1
    cp_sentinel1 = CompanionPolarizations(
        par_file = par_geometry, companion_delay = None
    )

    # Observation geometry calculated from orbit
    obs_geo_concordia = ObsGeo.from_companion_polarizations(
        incident, cp_concordia, True
    )
    obs_geo_discordia = ObsGeo.from_companion_polarizations(
        incident, cp_discordia, True
    )
    # a hack to get the spectral support for S1
    obs_geo_sentinel1 = ObsGeo.from_companion_polarizations(
        incident, cp_sentinel1, True
    )
    return ObsGeoTrio(obs_geo_concordia, obs_geo_discordia, obs_geo_sentinel1)


def build_performance_file(par):
    fstr_dual = sar_perf.sarperf_files(
        par.path, par.rx_cpc_name, mode=par.mode, runid=par.run_id, parpath=par.parfile
    )
    fstr_ati = sar_perf.sarperf_files(
        par.path, par.rx_ipc_name, mode=par.mode, runid=par.run_id, parpath=par.parfile
    )
    fstr_s1 = sar_perf.sarperf_files(
        par.path,
        "sentinel",
        is_bistatic=False,
        mode=par.mode,
        runid=par.run_id,
        parpath=par.parfile,
    )
    return fstr_dual, fstr_ati, fstr_s1


def read_scene(scn_file, size_cut, read_function):
    """Read california data and SWAN data
    Image size, let us arbitrarily do (20,20)
    For now set the rotation angle to zero, so that the input grids can be
    aligned properly
    Otherwise, make sure that you run SWAN on the according, rotated gridi
    as well
    """
    # TODO: we should refactor this, California cannot be hard coded as only option
    # AT: REVIEW
    dic_out, dx = read_function(scn_file, smp_out=1e3, rot_angle=0)
    tsc_all, wind_all, sst_all = dic_out["tsc"], dic_out["wnd"], dic_out["sst"]
    # Cut model:
    # ToDo: Handle irregular grid
    tsc, wind, sst, xs, ys = cut_scene(
        tsc_all, wind_all, sst_all, dx, size_cut[0], size_cut[1]
    )
    model = {
        "tsc_u": tsc[:, :, 0],
        "tsc_v": tsc[:, :, 1],
        "wnd_u": wind[:, :, 0],
        "wnd_v": wind[:, :, 1],
        "sst": sst,
    }
    model["wnd_norm"] = numpy.sqrt(model["wnd_u"] ** 2 + model["wnd_v"] ** 2)

    # Project current to estimate roughly interior currents:
    model["ic_u"], model["ic_v"] = project_deep_currents(model["tsc_u"], model["tsc_v"])
    model["dx"] = dx
    model["dy"] = dx
    # mean values
    mean_model = {}
    for key in model.keys():
        mean_model[key] = numpy.mean(model[key])

    # compute divergence of currents
    # TODO: recompute accurate divergence and gradient
    # Here dx = dy
    model["dudy"], model["dudx"] = numpy.gradient(model["tsc_u"], dx, dx)
    model["dvdy"], model["dvdx"] = numpy.gradient(model["tsc_v"], dx, dx)

    model["dicudy"], model["dicudx"] = numpy.gradient(model["ic_u"], dx, dx)
    model["dicvdy"], model["dicvdx"] = numpy.gradient(model["ic_v"], dx, dx)

    # compute SST  and wind norm anomalies
    for key in ("sst", "wnd_norm"):
        # variations should not be too big and scene size also not too large
        model[f"{key}_anomaly"] = model[key] - mean_model[key]
    return model, mean_model


def cut_scene(tsc_all, wind_all, sst_all, dx, sizeaz, sizer):
    """Cut scene from Ocean dynamics model to IWS range
    Input: Current, wind, sst, grid spacing in km
    Output: Cut current, wind, sst, size of domain in x and y
    """
    # Cut size to IWS range
    dy = dx * 1.0
    slicex = slice(int(sizeaz[0] / dy), int(sizeaz[1] / dy))
    slicey = slice(int(sizer[0] / dx), int(sizer[1] / dx))
    tsc = tsc_all[slicex, slicey, :]
    wind = wind_all[slicex, slicey, :]
    sst = sst_all[slicex, slicey]
    xs = dx * numpy.arange(tsc.shape[1])
    ys = dy * numpy.arange(tsc.shape[0])
    return tsc, wind, sst, xs, ys


def construct_swan_filepath(
    swan_path: str, swan_dir: str, sizeaz: Sequence = None, sizer: Sequence = None
) -> str:
    """
    Constructs the path to the SWAN netCDF file.

    The file name includes the boundaries of the azimuth and range coordinates
    if those are passed to the function as arguments. The file name constructed
    has the format:
    {swan_ascii_filename}_x_{min_range}_{max_range}_y_{min_azimuth}_{max_azimuth}

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate (Default Value is None).
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate (Default value is None).

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    input_file_name, _ = os.path.splitext(os.path.basename(swan_path))
    if (sizer is None) or (sizeaz is None):
        filename = os.path.join(swan_dir, input_file_name + ".nc")
    else:
        xmin, xmax = sizer
        ymin, ymax = sizeaz
        xy = f"x_{int(xmin // 1000):03}_{int(xmax // 1000):03}_y_{int(ymin // 1000):03}_{int(ymax // 1000):03}"
        filename = os.path.join(swan_dir, input_file_name + "_" + xy + ".nc")
    return filename


def partition_swan_spectra(
    swan_path: str, swan_dir: str, sizeaz: Sequence, sizer: Sequence
) -> str:
    """
    Reads the output of the SWAN model, partitions it into a smaller dataset and
    stores the result as netCDF.

    The output of swan can be large, in the order of GB. Partitioning it, and
    saving the smaller partitioned dataset into netCDF format can be useful as
    it allows the creation of smaller test cases.

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate.
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate.

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    if not has_wavespectra:
        logger.error(
            "Reading the output of SWAN in ASCII requires the wavespectra package"
        )
        raise ImportError
    logger.debug("Read swan dataset.")
    ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
    logger.debug("End read swan.")
    ymin, ymax = sizeaz
    xmin, xmax = sizer
    Iy = (ws.lat >= ymin) & (ws.lat < ymax)
    Ix = (ws.lon >= xmin) & (ws.lon < xmax)
    logger.debug("Partioning data.")
    ws = ws.where(Ix & Iy, drop=True)
    out_file = construct_swan_filepath(swan_path, swan_dir, sizeaz, sizer)
    logger.debug(f"Saving output to netcdf at {out_file}")
    ws.to_netcdf(out_file)
    return out_file


def read_swan_spectra(
    swan_path: str, sizeaz: list, sizer: list
):  # -> wavespectra.specdataset.SpecDataset:
    """Read the SWAN data and crop
    we read it in a one-dimensional way, because
    alpha=-obsgeo.bist_ang[0][j] wavespectra does weird
    things
    """
    if not has_wavespectra:
        logger.error(
            "Reading the output of SWAN in ASCII requires the wavespectra package"
        )
        raise ImportError
    logger.debug("read swan")
    ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
    logger.debug("end read swan")
    Iy = (ws.lat >= sizeaz[0]) & (ws.lat < sizeaz[1])
    Ix = (ws.lon >= sizer[0]) & (ws.lon < sizer[1])
    ws = ws.where(Ix & Iy, drop=True)
    return ws


def project_deep_currents(tsc_u: numpy.ndarray, tsc_v: numpy.ndarray):
    # currents at a bit of depth (I assume a ratio of 1/100 depth vs
    # horizontal scales)
    ic_u = numpy.zeros(tsc_u.shape)
    ic_v = numpy.zeros(tsc_v.shape)
    # interior currents
    ic_u = scipy.signal.convolve2d(tsc_u, numpy.ones((3, 3)) / 3 / 3, "same")
    ic_v = scipy.signal.convolve2d(tsc_v, numpy.ones((3, 3)) / 3 / 3, "same")
    return ic_u, ic_v


def generate_wind(nb_points: int, wnd_norm: float) -> dict:
    model = {}
    #model["wnd_norm"] = numpy.array([numpy.arange(0, 30, 2),] * nb_points).T
    model["wnd_dir"] = numpy.array([numpy.arange(0, 361, 15),] * nb_points).T
    model["wnd_norm"] = numpy.full(model["wnd_dir"].shape, wnd_norm)
    model["wnd_u"] = wnd_norm * numpy.cos(numpy.deg2rad(model["wnd_dir"]))
    model["wnd_v"] = wnd_norm * numpy.sin(numpy.deg2rad(model["wnd_dir"]))
    model["wnd_anomaly"] = model["wnd_norm"] - numpy.mean(model["wnd_norm"])
    return model
