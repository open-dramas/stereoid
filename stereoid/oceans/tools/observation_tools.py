import logging
from collections import namedtuple
from typing import Optional

from drama.geo.bistatic_pol import CompanionPolarizations
import stereoid.sar_performance as sar_perf
from stereoid.oceans import ObsGeo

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
