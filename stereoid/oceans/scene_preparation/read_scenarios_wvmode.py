"""Sparse scene reader for Sentinel-1 wave mode imagettes with colocated WW3 spectra.

The scene is a WW3 station file with one station per S1 WV imagette (spectrum, wind,
heading, incidence), built with ``build_ww3_station_file.py`` and
``merge_station_files.py``. ``read_scenario_wv_mode_ifremer`` lays the selected
imagettes out on an (n_rows, 2) grid, one imagette per cell; ``wv_mode_batches``
splits the file into one forward run per day, pass direction and polarization.
"""
import datetime
from typing import Tuple

import numpy as np
import xarray as xr
from drama.geo import QuickRadarGeometry

WV_SWATHS = ("wv1", "wv2")  # grid columns of the sparse WV scene


def _wv_time_range(par):
    """Optional ``wv_time_range = ['YYYY-MM-DDThh:mm', 'YYYY-MM-DDThh:mm']`` (end exclusive)."""
    tr = getattr(par, 'wv_time_range', None)
    if tr is None or (isinstance(tr, str) and tr.strip() == 'None'):
        return None
    return [np.datetime64(datetime.datetime.strptime(str(t).strip().strip("'\""), '%Y-%m-%dT%H:%M')) for t in tr]


def wv_mode_grid(stations: xr.Dataset, ascending: bool, txpol: str, time_range=None) -> np.ndarray:
    """Station labels of the sparse WV scene, shape (n_rows, 2).

    Column 0 holds the wv1 imagettes and column 1 the wv2 imagettes of the selected
    pass direction and polarization (co-pol of ``txpol``), each in time order.
    The shorter column is padded with -1.
    """
    sel = (stations.ascending.values.astype(bool) == bool(ascending)) & (stations.pol.values == 2 * txpol.lower())
    if time_range is not None:
        t = stations.sar_time.values
        sel &= (t >= time_range[0]) & (t < time_range[1])
    cols = []
    for swath in WV_SWATHS:
        idx = np.flatnonzero(sel & (stations.swath.values == swath))
        cols.append(stations.station.values[idx[np.argsort(stations.sar_time.values[idx], kind='stable')]])
    grid = np.full((max(len(c) for c in cols), len(WV_SWATHS)), -1, dtype=np.int64)
    for j, c in enumerate(cols):
        grid[:len(c), j] = c
    return grid


def wv_mode_batches(par) -> list:
    """Configuration overrides that together cover every station of the WV station file.

    One run per (UTC day, pass direction, polarization) that has imagettes, restricted
    to ``wv_time_range`` if set; pass each one to ``run_stereoid_fwd(..., overrides=...)``.
    The run name gets ``_<YYYYMMDD>_<asc|dsc>_tx_<v|h>`` appended, so every run has its
    own run directory (input scene, config, L1c).
    """
    stations = xr.open_dataset(getattr(par, 'scene_file'))
    run_name = getattr(par, 'run_name')
    t = stations.sar_time.values
    sel = np.ones(t.shape, bool)
    tr = _wv_time_range(par)
    if tr is not None:
        sel = (t >= tr[0]) & (t < tr[1])
    keys = sorted(set(zip(t[sel].astype('datetime64[D]'),
                          stations.ascending.values[sel].astype(bool),
                          stations.pol.values[sel])), key=lambda k: (k[0], not k[1], k[2] != 'vv'))
    batches = []
    for day, ascending, pol in keys:
        start, end = day.astype('datetime64[m]'), (day + 1).astype('datetime64[m]')
        if tr is not None:
            start, end = max(start, tr[0].astype('datetime64[m]')), min(end, tr[1].astype('datetime64[m]'))
        batches.append({
            'ascending': bool(ascending), 'txpol': str(pol[0]).upper(),
            'wv_time_range': [str(start), str(end)],
            'run_name': f"{run_name}_{str(day).replace('-', '')}_{'asc' if ascending else 'dsc'}_tx_{pol[0]}"})
    return batches


def read_scenario_wv_mode_ifremer(par) -> Tuple[dict, float]:
    """Sparse scene with one cell per Sentinel-1 wave mode imagette.

    Reads a WW3 station file (one station per S1 WV imagette, see
    ``build_ww3_station_file.py``) and lays the selected imagettes out on an
    (n_rows, 2) grid: column 0 holds wv1, column 1 wv2. Unused cells are NaN and
    skipped by the forward model. The ground-range spacing between the two columns
    is chosen such that the geometry built from ``inc_near`` (the wv1 incidence)
    gives the wv2 incidence in column 1.

    Stations are selected by pass direction (``ascending``), polarization (co-pol of
    ``txpol``) and optionally ``wv_time_range``. ``wv_mode_batches`` splits the
    file into one run per day, pass direction and polarization.

    Each imagette is rotated into its own radar frame using its along-track heading:
    ``rot_angle`` is the heading (rad, clockwise from north), as for the swath reader,
    so that ``wnd_u`` is along ground range and ``wnd_v`` along azimuth. The WW3
    spectrum of each cell is taken from the station ``ws_station`` and rotated by the
    same per-cell angle in the spectrum tools. The WW3 run has no currents.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Forward-model configuration.

    Returns
    -------
    tuple[dict, float]
        Scene dictionary in the workbench format and the ground-range spacing
        between the wv1 and wv2 columns in metres.
    """
    scene_file  = getattr(par, 'scene_file')
    ascending   = bool(getattr(par, 'ascending'))
    txpol       = getattr(par, 'txpol')
    inc_near    = float(getattr(par, 'inc_near'))

    print('Reading WV station data from', scene_file)
    stations = xr.open_dataset(scene_file)

    # Geometry: column 0 at the wv1 incidence (inc_near), column 1 at the wv2 incidence
    inc = [float(np.unique(stations.incidence.values[stations.swath.values == s])[0]) for s in WV_SWATHS]
    if abs(inc_near - inc[0]) > 1e-6:
        raise ValueError(f"inc_near must be the wv1 incidence ({inc[0]} deg) for the WV reader, got {inc_near}")
    qgeo = QuickRadarGeometry(693e3, degrees=True)  # same orbit height as ObsGeo's default h_orb
    dx = float(qgeo.inc_to_gr(inc[1]) - qgeo.inc_to_gr(inc[0]))

    # Station layout
    grid = wv_mode_grid(stations, ascending, txpol, _wv_time_range(par))
    if not (grid >= 0).any():
        raise ValueError("No WV stations selected (check ascending, txpol and wv_time_range)")
    if grid.shape[0] < 2:  # the spectrum tools need at least two azimuth rows
        grid = np.vstack([grid, np.full((1, grid.shape[1]), -1)])
    valid = grid >= 0
    pos = np.searchsorted(stations.station.values, grid[valid])  # station labels are sorted

    def to_grid(values):
        out = np.full(grid.shape, np.nan)
        out[valid] = np.asarray(values, dtype=float)[pos]
        return out

    lat     = to_grid(stations.lat.values)
    lon     = to_grid(stations.lon.values)
    heading = np.radians(to_grid(stations.heading.values))
    u10     = to_grid(stations.u10.values)
    v10     = to_grid(stations.v10.values)

    # (east, north) -> (ground range, azimuth), as in data2swath with rot_angle = northing + pi/2
    wnd_u = np.cos(heading) * u10 - np.sin(heading) * v10
    wnd_v = np.sin(heading) * u10 + np.cos(heading) * v10

    n_sel = valid.sum(0)
    print(f"WV stations: {n_sel[0]} wv1, {n_sel[1]} wv2 "
          f"({'ascending' if ascending else 'descending'}, {2 * txpol.lower()}), grid {grid.shape}")

    dic_out = {
        'wnd': np.stack([wnd_u, wnd_v], axis=-1),
        # No currents in the WW3 run. Zero everywhere (also in empty cells) so that
        # current gradients stay finite next to empty cells.
        'tsc': np.zeros(grid.shape + (2,)),
        'lon': lon,
        'lat': lat,
        'az': np.arange(grid.shape[0], dtype=float),  # row index, not a distance
        'grg': np.arange(grid.shape[1]) * dx,
        'grid_spacing': dx,
        'rot_angle': heading,
        'ws_station': grid,
    }

    return dic_out, dx
