import logging
import numpy
from collections import namedtuple
from typing import Tuple, Optional

from drama.geo.bistatic_pol import CompanionPolarizations
import stereoid.sar_performance as sar_perf
from stereoid.oceans import ObsGeo


# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])


def build_geometry(par_geometry: str, incident: float,
                   dau: Optional[float] = 300e3):
    """
    Compute geometry and performance.
    Input:
    par_geometry: Option file 
    incident: incident angle (rad)
    dau = 300e3 : distance between satellite (m)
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
        par_file=par_geometry, companion_delay=None
    )

    # Observation geometry calculated from orbit
    obs_geo_concordia = ObsGeo.from_companion_polarizations(
        incident, cp_concordia, degrees=False
    )
    obs_geo_discordia = ObsGeo.from_companion_polarizations(
        incident, cp_discordia, degrees=False
    )
    # a hack to get the spectral support for S1
    obs_geo_sentinel1 = ObsGeo.from_companion_polarizations(
        incident, cp_sentinel1, degrees=False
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


def set_polarization(rxpol: str) -> Tuple[str, list]:
    if rxpol == 'mM':
        polbase = ['m', 'M']
    elif rxpol == 'IO':
        polbase = ['I', 'O']
    else:
        logger.info("Unknown rxpol, defaulting to mM")
        rxpol = 'mM'
        polbase = ['m', 'M']
    return rxpol, polbase


def compute_rotation(alpha_rot: float, ws: dict
                     ) -> Tuple[numpy.ndarray, numpy.ndarray]:
    # rotations with alpha_rot in radians
    kx_h = ws["k_x"] * numpy.cos(alpha_rot) + ws["k_y"] * numpy.sin(alpha_rot)
    ky_h = ws["k_y"] * numpy.cos(alpha_rot) - ws["k_x"] * numpy.sin(alpha_rot)
    xy = numpy.column_stack((ws["k_x"].flatten(), ws["k_y"].flatten()))
    uv = numpy.column_stack((kx_h.flatten(), ky_h.flatten()))
    return xy, uv
