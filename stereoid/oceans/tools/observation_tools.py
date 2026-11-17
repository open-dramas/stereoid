import logging
from collections import namedtuple
from typing import Tuple, Optional

import numpy as np
from drama.geo.bistatic_pol import CompanionPolarizations
from scipy import interpolate

import stereoid.sar_performance as sar_perf
from stereoid.instrument import ObsGeo

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])


def build_geometry(par_geometry: str, incident: float, dau: float, ascending: bool = True):
    """Build observation geometries for the two companions and Sentinel-1.

    Parameters
    ----------
    par_geometry : str
        Path to the mission geometry configuration file.
    incident : float
        Near-range incidence angle in radians.
    dau : float
        Along-track separation between the transmitter and companion in metres.
    ascending : bool, default=True
        Whether the pass is ascending. The companion geometry (receiver
        incidence, bistatic angle, polarization rotations) differs between
        ascending and descending passes.

    Returns
    -------
    ObsGeoTrio
        Named tuple containing the Concordia, Discordia, and Sentinel-1
        ``ObsGeo`` instances.

    The companion instances use opposite delays to represent the leading and
    trailing formation geometries.
    """

    # Geometry and Performance
    # We need two instances since the geometry for the two Harmonies is not symmetric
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
        incident, cp_concordia, ascending=ascending, degrees=False
    )
    obs_geo_discordia = ObsGeo.from_companion_polarizations(
        incident, cp_discordia, ascending=ascending, degrees=False
    )
    # a hack to get the spectral support for S1
    obs_geo_sentinel1 = ObsGeo.from_companion_polarizations(
        incident, cp_sentinel1, ascending=ascending, degrees=False
    )
    return ObsGeoTrio(obs_geo_concordia, obs_geo_discordia, obs_geo_sentinel1)


def build_performance_file(par):
    """Load radar-performance file references for the forward-model sensors.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Forward-model configuration with mission, receiver, and mode settings.

    Returns
    -------
    tuple
        Performance data for the dual-pol companion, ATI companion, and
        Sentinel-1, in that order.

    The function resolves the performance files used later when simulating
    instrument noise.
    """
    fstr_dual = sar_perf.sarperf_files(
        par.main_path, par.rx_cpc_name, mode=par.mode, parpath=par.mission_config_file
    )
    fstr_ati = sar_perf.sarperf_files(
        par.main_path, par.rx_ipc_name, mode=par.mode, parpath=par.mission_config_file
    )
    fstr_s1 = sar_perf.sarperf_files(
        par.main_path,
        "sentinel",
        is_bistatic=False,
        mode=par.mode,
        parpath=par.mission_config_file,
    )
    return fstr_dual, fstr_ati, fstr_s1


def set_polarization(rxpol: str) -> Tuple[str, list]:
    """Resolve the receive polarization basis.

    Parameters
    ----------
    rxpol : str
        ``'mM'`` or ``'IO'``. Any other value falls back to ``'mM'``.

    Returns
    -------
    rxpol : str
        The resolved polarization basis.
    polbase : list of str
        The two channel labels, ``['m', 'M']`` or ``['I', 'O']``.
    """
    if rxpol == 'mM':
        polbase = ['m', 'M']
    elif rxpol == 'IO':
        polbase = ['I', 'O']
    else:
        logger.info("Unknown rxpol, defaulting to mM")
        rxpol = 'mM'
        polbase = ['m', 'M']
    return rxpol, polbase

# this function provides the input and output (kx,ky) to be used in wrappers.griddata_step1
# it does not do the actual rotation
# the interpolation algorithm for rotations is split up, because all spectra at the same incident angle require
# (more-or-less) the same rotation and it is rather slow
def compute_rotation(alpha_rot: float, ws: dict
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate a Cartesian wavenumber grid.

    Parameters
    ----------
    alpha_rot : float
        Rotation angle in radians.
    ws : dict
        Wavenumber grid with ``k_x`` and ``k_y`` arrays.

    Returns
    -------
    xy : numpy.ndarray
        Original grid points, shape ``(n, 2)``.
    uv : numpy.ndarray
        Rotated grid points, shape ``(n, 2)``.

    The outputs are used with ``interp_weights`` to resample a spectrum onto
    the rotated grid.
    """
    # rotations with alpha_rot in radians
    kx_h = ws["k_x"] * np.cos(alpha_rot) + ws["k_y"] * np.sin(alpha_rot)
    ky_h = ws["k_y"] * np.cos(alpha_rot) - ws["k_x"] * np.sin(alpha_rot)
    xy = np.column_stack((ws["k_x"].flatten(), ws["k_y"].flatten()))
    uv = np.column_stack((kx_h.flatten(), ky_h.flatten()))
    return xy, uv

# this function does an actual rotation
def compute_rotation_polar(alpha_rot: float, ws: dict):
    """Rotate a polar spectrum in direction.

    Parameters
    ----------
    alpha_rot : float
        Rotation angle in radians.
    ws : dict
        Spectrum ``S`` on ``(phi, k)`` and direction axis ``phi`` in radians.

    Returns
    -------
    numpy.ndarray
        Spectrum interpolated at ``phi - alpha_rot``.

    The spectrum is tiled over three periods before linear interpolation so
    the rotation wraps around correctly in direction.
    """
    # angles
    S=ws['S']
    phi=ws['phi']
    phi_int=phi-alpha_rot

    # interpolation in polar coordinates is tricky due to wrapping, we will do this copying the spectrum a few times
    phi=np.append(np.append(phi-2*np.pi,phi),phi+2*np.pi)
    S=np.vstack((S,S,S))

    # interpolate all k-columns at once (avoids a Python loop + interp1d object per column,
    # this is called per-pixel so it dominated runtime)
    f = interpolate.interp1d(phi, S, axis=0)
    S_int = f(phi_int)

    return S_int
