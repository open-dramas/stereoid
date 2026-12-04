import logging
from collections import namedtuple
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import convolve2d
import xarray as xr
from scipy.spatial import cKDTree
import gc

import stereoid.oceans.waves.wave_spectra as swave_spectra
import stereoid.oceans.waves.spectral_conversions as spectral_conv
import stereoid.oceans.waves.high_resolution_var as hr_var
import stereoid.utils.tools as tools
from stereoid.oceans.forward_models import SAR_spectra as SAR_model
from stereoid.instrument import ObsGeoAngles
import stereoid.oceans.tools.observation_tools as obs_tools
from stereoid.oceans.forward_models.wrappers import (
    interp_weights as griddata_step1,
    interpolate as griddata_step2,
)
from stereoid.oceans.scene_preparation import scene_tools
import stereoid.oceans.visualization.wave_spectra_plot as wsplt

import psutil
import os
import ctypes
# libc = ctypes.CDLL("libc.so.6")

process = psutil.Process(os.getpid())

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])
G = 9.81


def _trapezoid_weights(coordinates: np.ndarray) -> np.ndarray:
    coordinates = np.asarray(coordinates)
    if coordinates.ndim != 1 or coordinates.size < 2:
        raise ValueError("at least two one-dimensional coordinates are required")

    weights = np.empty_like(coordinates, dtype=float)
    weights[0] = 0.5 * (coordinates[1] - coordinates[0])
    weights[-1] = 0.5 * (coordinates[-1] - coordinates[-2])
    weights[1:-1] = 0.5 * (coordinates[2:] - coordinates[:-2])
    return weights


def conv2(x, y, mode='same'):
    return np.rot90(convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)


def _cap_merge_wavenumber(k_l, ws, margin: float = 0.9):
    """Cap the long/short-wave merge wavenumber to the model's resolved range.

    Beyond the highest wavenumber resolved by the WW3/SWAN frequency grid, the
    long-wave spectrum collapses to zero (see SWAN2Polar), so merging there
    would blend against spurious zero energy instead of real long-wave energy.
    """
    if ws is None or not hasattr(ws, "freq"):
        return k_l
    k_resolved_max = (2 * np.pi * np.max(ws.freq.values)) ** 2 / G
    return np.minimum(k_l, margin * k_resolved_max)


def _elfouhaily_long_wave_curvature(k, phi, u_10, phi_w, fetch):
    """Parametric Elfouhaily long-wave curvature spectrum.

    Used as a stable substitute for the WW3 long-wave spectrum, solely for
    computing the wave-breaking fraction q, which is far more sensitive to
    local discontinuities/noise in the long-wave spectrum than the rest of
    the SAR spectrum computation.
    """
    kgrid, phigrid = np.meshgrid(k, phi)
    deltaphi = np.angle(np.exp(1j * (phigrid - phi_w)))
    S_elf = np.where(
        kgrid > 0,
        swave_spectra.DandP_spread(kgrid, deltaphi, u_10, fetch) * swave_spectra.elfouhaily(kgrid, u_10, fetch) / kgrid,
        0,
    )
    return kgrid ** 4 * S_elf

def run_partition_swan(par, partition: bool):
    if partition:
        logger.debug('Partitioning the SWAN dataset.')
        sizeaz = getattr(par,'sizeaz')
        sizer = getattr(par,'sizer')
        swan_file = getattr(par,'swan_file')
        swan_dir = getattr(par,'swan_dir')
        ws = scene_tools.partition_swan_spectra(swan_file,swan_dir,sizeaz, sizer)
    else:
        import wavespectra
        logger.debug('Converting the entire SWAN dataset to netCDF.')
        ws = wavespectra.read_swan(par.swan_file, dirorder=True, as_site=True)
        out_file = scene_tools.construct_swan_filepath(par.swan_file,par.swan_dir,None, None)
        logger.debug(f'Saving output to netcdf at {out_file}')
        ws.to_netcdf(out_file)
        logger.info('Finished reading SWAN spectra')

def wave_number_grids_polar(lambda_min: float, lambda_max: float, n_k: int) -> dict:
    """Create a logarithmic polar wavenumber grid from wavelength limits.

    Parameters
    ----------
    lambda_min : float
        Minimum wavelength in metres.
    lambda_max : float
        Maximum wavelength in metres.
    n_k : int
        Number of radial wavenumber samples.

    Returns
    -------
    dict
        Grid arrays with keys ``k``, ``omega``, ``phi``, ``dk``, and ``dphi``.

    The grid spans the requested wavelength range and uses 72 evenly spaced
    directions over a full circle.
    """
    k_min = 2 * np.pi / lambda_max  # minimum wave number
    k_max = 2 * np.pi / lambda_min  # should at least pass the Bragg wave
    # number
    # k_x = k_min * np.arange(1, n_k + 1)
    # vector of wave numbers (single side)
    k = 10 ** np.linspace(np.log10(k_min), np.log10(k_max), n_k)

    # directions
    nphi = 72
    phi = np.linspace(-np.pi, np.pi, nphi)

    # angular velocity
    omega = np.where(k > 0, np.sqrt(G * k), 0)

    # resolution
    dk = np.gradient(k)
    dphi = 2 * np.pi / nphi * np.ones(len(phi))

    return {"k": k, "omega": omega, "phi": phi, "dk": dk, "dphi": dphi}


def wave_number_grids(lambda_min, lambda_max, n_k) -> dict:
    """Wavelengths and wave number on grids
    Parameters:
    -----------
    lambda_min: float
        Min wavelength value
    lambda_max: float
        Max wavelength value
    n_k: int
        Number of wavelength in the grid
    Returns
    -------
    dict
       Dictionaryy with k_x, k_y, k, omega, phi, dks
    """
    k_min = 2 * np.pi / lambda_max  # minimum wave number
    k_max = 2 * np.pi / lambda_min  # should at least pass the Bragg wave
    # number
    # k_x = k_min * np.arange(1, n_k + 1)
    # vector of wave numbers (single side)
    k_x = np.reshape(10 ** np.linspace(np.log10(k_min), np.log10(k_max), n_k), (1, n_k))
    
    # extend domain (distance increase higher wave noms)
    # k_x[20:] = k_x[20:] * 1.015 ** np.arange(2, n_k - 20)
    # double sided spectrum
    k_x = np.append(np.append(-np.flip(k_x), 0), k_x)
    dk = _trapezoid_weights(k_x.ravel())
    # two-dimensionnal
    k_x = np.dot(np.ones((n_k * 2 + 1, 1)), k_x.reshape(1, n_k * 2 + 1))
    k_y = np.transpose(k_x)
    k = np.sqrt(k_x ** 2 + k_y ** 2)
    omega = np.where(k > 0, np.sqrt(G * k), 0)
    # 0 is cross-track direction waves, 90 along-trac
    phi = np.arctan2(k_y, k_x)
    # patch size matrix, Compute the outer product of two vectors.
    dks = np.outer(dk, dk)
    return {"k_x": k_x, "k_y": k_y, "k": k,
            "omega": omega, "phi": phi, "dks": dks}


def wave_number_grids_sar(scene_size, dx=5, dy=5):
    """
    Wave numbers for SAR spectra in a Cartesian grids (kx=cross,ky=along)
    Parameters:
    -----------
    scene_size: int
        Number of points in the x and y direction
    dx = 5 : float
        Range resolution
    dy = 15: float
        Azimuthal resolution
    Returns
    -------
    dict
       Dictionary with k_x, k_y, k, omega, phi, dks
    """
    Nx = int(scene_size / dx)
    Ny = int(scene_size / dy)
    dkx = 2 * np.pi / scene_size  # (Nx*dx)  # deviates slightly from scene size
    dky = 2 * np.pi / scene_size  # (Ny*dy)
    
    kx = 2 * np.pi * np.fft.fftfreq(Nx, dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, dy)
    
    if Nx % 2 == 0:
        idx = np.argmin(kx)
        kx = np.delete(kx,idx)
        Nx = len(kx)
    if Ny % 2 == 0:
        idx = np.argmin(ky)
        ky = np.delete(ky,idx)
        Ny = len(ky)
    
    # reshape kx for broadcasting
    kx = kx.reshape((1, Nx))
    # create a meshgrid from kx
    kx = np.dot(np.ones((Ny, 1)), kx)
    
    
    ky = ky.reshape((Ny, 1))
    ky = np.dot(ky, np.ones((1, Nx)))
    k = np.sqrt(kx ** 2 + ky ** 2)
    omega = np.sqrt(G * k)  # angular velocity

    # 0 is cross-track direction waves, 90 along-track
    phi = np.arctan2(ky, kx)

    # 0 is cross-track direction waves, 90 along-track
    dks = dkx * dky * np.ones(kx.shape)
    return {"k_x": kx, "k_y": ky, "k": k,
            "omega": omega, "phi": phi, "dks": dks}


def spectral_looks(par, model: dict) -> float:
    """Number of independent looks of one output SAR spectrum.

    Each spectrum is modelled as the periodogram of a tile of
    ``SAR_spectra_lambda_max`` by ``SAR_spectra_lambda_max`` metres, so the number
    of looks is the number of such tiles in one output cell:
    ``n = (L_az / lambda_max) * (L_grg / lambda_max)``, at least 1.

    The cell extent is ``model['cell_size']`` (azimuth, ground range) in metres
    when the scene reader sets it (sparse scenes such as the S1 wave mode
    imagettes), otherwise ``spec_samp`` times ``model['grid_spacing']``. Without
    either (e.g. the LUT, whose grid has no physical spacing) the configured
    ``SAR_spectra_looks`` is used.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Configuration with ``spec_samp``, ``SAR_spectra_lambda_max`` and, as
        fallback, ``SAR_spectra_looks``.
    model : dict
        Scene dictionary.

    Returns
    -------
    float
        Number of looks.
    list of float or None
        Cell extent (azimuth, ground range) in metres, ``None`` when the
        configured ``SAR_spectra_looks`` is used.
    """
    lambda_max = getattr(par, 'SAR_spectra_lambda_max')
    if 'cell_size' in model:
        cell_size = np.broadcast_to(np.asarray(model['cell_size'], dtype=float), (2,))
    elif 'grid_spacing' in model:
        spec_samp = getattr(par, 'spec_samp')
        cell_size = np.asarray(spec_samp, dtype=float) * float(model['grid_spacing'])
    else:
        n = getattr(par, 'SAR_spectra_looks')
        print(f'Spectral looks: no cell size in the scene, using SAR_spectra_looks = {n}')
        return n, None
    n = max(float(cell_size[0] / lambda_max * cell_size[1] / lambda_max), 1.0)
    print(f'Spectral looks: {n:g} ({cell_size[0]:g} m x {cell_size[1]:g} m cell, '
          f'{lambda_max:g} m tiles)')
    return n, [float(cell_size[0]), float(cell_size[1])]


def rotation_cutoff(HX_angles, wn_grid):
    """Precompute interpolation weights for rotating a spectrum into the bistatic frame.

    Parameters
    ----------
    HX_angles : ObsGeoAngles
        Companion observation angles (``inc_m``, ``inc_b``, ``bist_ang``) in
        radians.
    wn_grid : dict
        Cartesian wavenumber grid with ``k_x`` and ``k_y``.

    Returns
    -------
    vtx : numpy.ndarray
        Vertex indices of the enclosing Delaunay triangles.
    wts : numpy.ndarray
        Barycentric interpolation weights.

    The rotation angle is that of the monostatic-equivalent frame of the
    bistatic geometry. Use the outputs with ``wrappers.interpolate``.
    """
    alpha_rot   = np.arctan2(np.sin(HX_angles.bist_ang) * np.sin(HX_angles.inc_b),
                             np.sin(HX_angles.inc_m) + np.cos(HX_angles.bist_ang) * np.sin(HX_angles.inc_b))
    
    xy, uv      = obs_tools.compute_rotation(alpha_rot, wn_grid)
    vtx, wts    = griddata_step1(xy, uv)
    return vtx, wts


def compute_swh(grid_wn: dict) -> float:
    
    # FIXME: i think this grid is the SAR wn grid, not the wave spectrum
    dkx = grid_wn["k_x"][0, 1] - grid_wn["k_x"][0, 0]
    dky = grid_wn["k_y"][1, 0] - grid_wn["k_y"][0, 0]
    
    # PC: chamged Hs to m0
    m0 = np.sum(np.sum(grid_wn["S"] * dkx, axis=1) * dky, axis=0)
    Hs = 4*np.sqrt(m0)
    return Hs

# This function provides four options to construct the wave spectrum:
# 1) LUT type: local Elfouhaily long-wave spectrum with Kudry short-wave spectrum
# 2) Elf_noneq: local Elfouhaily long-wave spectrum with Kudry short-wave spectrum, short-wave alterations by currents
# 3) SWAN_noneq: SWAN long-wave spectrum with Kudry short-wave spectrum, short-wave alterations by currents
# 4) WW3: WW3 long-wave spectrum with Kudry short-wave spectrum, short-wave alterations by currents (same as 3, but for WW3 spectra)
def compute_spec(
    ws, 
    wn: dict, 
    model: dict, 
    SHP: list, 
    spec_type: str, 
    spec_model: str,
    ind: tuple, 
    fetch=0.0,
    k_l=None
):
    """Combine the local long- and short-wave contributions into a spectrum.

    Parameters
    ----------
    ws : xarray.Dataset or None
        Long-wave spectrum dataset, or ``None`` for spectrum models that do
        not use external wave spectra.
    wn : dict
        Wavenumber grid and associated coordinates.
    model : dict
        Scene fields, including local wind and current gradients.
    SHP : sequence[int]
        Two-dimensional scene shape.
    spec_type : str
        Spectral model selection, such as ``SWAN_noneq`` or ``LUT``.
    spec_model : str
        Source of the long-wave spectrum (for example, SWAN or WW3).
    ind : tuple[int, int]
        Azimuth and range index of the local scene pixel.
    fetch : float, optional
        Local fetch length in metres.
    k_l : float, optional
        Wavenumber separating long- and short-wave spectra.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray or None, float]
        Saturation spectrum, elevation spectrum, optional alternate spectrum
        used to estimate the wave-breaking fraction, and peak wavenumber.

    The function converts the selected long-wave input, builds the short-wave
    component, and merges them according to the chosen spectral model.
    """
    
    # Local wind
    i, j        = ind
    nwnd_local  = model["wnd_norm"][i, j]
    rwnd_dir    = model["wnd_dir"][i, j]
    B_q         = None  # alternate merged spectrum, used only for the wave-breaking fraction q for WW3
    S_lw        = 0.0
    B_lw        = 0.0

    if spec_type in ("SWAN_noneq", "Elf_noneq", "WW3"):
        if ws is None:
            S_lw = 0  # this is going to screw us
            print("SWAN wave spectrum not found!")

        elif spec_model == "WW3":
            ws = ws.assign_coords({"dir": (270 - ws.dir) % 360})
            ws = ws.sortby("dir")
            ws_dir = ws.dir
            if 'ws_station' in model:
                # Sparse scene: the cell's own station, rotated into the cell's radar frame
                # (no wrap to [0, 360): the conversions use the first direction step)
                E = ws.efth.sel(station=model['ws_station'][i, j]).values
                ws_dir = ws_dir + np.degrees(model['rot_angle'][i, j])
            elif 'lat' in ws.dims:
                E = ws.efth.sel(lat=model['lat'][i,j], lon=model['lon'][i,j], method='nearest').values
            elif 'lat' in ws.coords:
                interp = SpectralInterpolator(ws, k=3)
                E = interp(model['lat'][i, j].item(),model['lon'][i, j].item())
            else:
                raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")

            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9), plotVec=rwnd_dir)

            if np.any(np.isnan(E)):
                S_lw = np.nan * np.ones((len(wn["phi"]),len(wn["k"])))

            else:
                S_lw = spectral_conv.SWAN2Polar(E, ws.freq.values, ws_dir.values, wn["k"], wn["phi"])
        else:
            ws_dir = (90 - (ws.dir - 180)) % 360
            E = ws.efth[0, j + i * SHP[1], :, :]
            E = np.array(E.values)
            S_lw = spectral_conv.SWAN2Polar(E, ws.freq.values, ws_dir.values, wn["k"], wn["phi"])
        
        B_lw = wn["k"] ** 4 * S_lw

    # short-wave spectrum
    if spec_type in ("SWAN_noneq", "WW3"):
        # here we create a local short-wave spectrum
        # it requies local wind speed and direction the non-equilibrium part for the energy balance comes from long waves
        
        # Wind-sea partition by wave age: a component is local (wind sea) if its
        # phase speed is below 1.3 * the local wind speed, regardless of direction,
        # so seas generated under a recently shifted wind are kept. Only fast,
        # non-local swell is excluded.
        # Based on Hansson & Phillips 2001 with directional requirement relaxed.
        k_temp, _   = np.meshgrid(wn["k"], wn["phi"])
        c_phase     = np.sqrt(9.81 / k_temp)
        wind_sea    = c_phase < 1.3 * nwnd_local
        S_ws        = np.where(wind_sea & np.isfinite(S_lw), S_lw, 0.0)
        
        if np.any(S_ws > 0):
            # This finds the peak in the directional spectrum
            k_p_0 = k_temp.ravel()[np.argmax(S_ws)]
            
            # This finds the peak in the integrated spectrum
            # Sk_ws = trapezoid(S_ws, wn['phi'], axis=0)
            # I_kp = np.argmax(Sk_ws)
            # k_p_0 = wn['k'][I_kp]
            
        else:
            # no wind sea found (e.g. very low wind): fall back to the full spectrum
            k_p_0 = k_temp.ravel()[np.nanargmax(S_lw)] 
            if not np.any(np.isfinite(S_lw)):
                print('Warning: no k_p could not be found. Using Elfouhaily spectrum.')
                Omega_c     = 0.84
                k_0         = 9.81 / model['wnd_norm'][i,j] ** 2
                k_p_elf     = k_0 * Omega_c ** 2
                k_p_0       = k_p_elf
        
        # Do not allow peak wavelength < 10 m
        k_p     = np.min((k_p_0, 2*np.pi/10 )) 
        
        Bm, B_neq, B_w, B_pc = swave_spectra.Kudry_spec_polar(
            wn["k"], 
            wn["phi"], 
            nwnd_local, 
            0, # Make sure fetch is not used
            rwnd_dir, 
            S=S_lw, # type:ignore
            k_cut=k_l,
            k_p=k_p
        )

        Sm = np.where(wn["k"] > 0, Bm * wn["k"] ** -4, 0)
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
            Sm, 
            wn["k"], 
            wn["phi"], 
            nwnd_local, 
            k_p, 
            m_star=0.9
        )
        Tw = 0
        mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}

        # the effects of currents on the short waves are captured using
        # transfer functions
        # the transfer functions do not consider relaxation,
        # so only apply this to short waves
        Nm = np.where(wn["k"] > 0, wn["omega"] / wn["k"] * Sm, 0)
        dN = (
              mod_transfer["ux"] * model["dudx"][i, j]
            + mod_transfer["vx"] * model["dvdx"][i, j]
            + mod_transfer["uy"] * model["dudy"][i, j]
            + mod_transfer["vy"] * model["dvdy"][i, j]
        )
        # wave action after current
        N = Nm + dN
        # curvature after current
        B_sw = np.where(wn["k"] > 0, N / wn["omega"] * wn["k"] * wn["k"] ** 4, 0)
        B_sw[B_sw < 0] = 0

        # Merge long and short wave spectra
        # k_l is the locus of the spectral merge
        if k_l is None: 
            k_l = 10*k_p
        
        B = swave_spectra.merge_spectra_polar(B_lw, B_sw, wn["k"], wn["phi"], k_l)

        # for WW3 q only: swap the WW3 long-wave spectrum for a parametric
        # Elfouhaily one, since q is far more sensitive to noise/artifacts
        # in the long-wave spectrum than the rest of the pipeline
        if spec_model == "WW3":
            fetch       = swave_spectra.fetch_from_kp(k_p,nwnd_local)
            B_lw_elf    = _elfouhaily_long_wave_curvature(wn["k"], wn["phi"], nwnd_local, rwnd_dir, fetch)
            B_q         = swave_spectra.merge_spectra_polar(B_lw_elf, B_sw, wn["k"], wn["phi"], k_l)

    elif spec_type == 'Elf_noneq':
        # FIXME we don't need these two variables if we are not going to use dB
        # wnd_anomaly = model["wnd_anomaly"][i, j]
        # wnd_transfer = mod_transfer["wnd"]

        # this creates a mean Kudry spectrum using local wind speed
        # and direction
        # the non-equilibrium part of the spectrum comes from a mean
        # Elfouhaily spectrum

        # Compute k_p based on non-directional (1D) spectrum
        # Prevents peak from swell being identified as max
        Sk_lw = trapezoid(S_lw, wn['phi'], axis=0)
        I_kp = np.argmax(Sk_lw)
        k_p_0 = wn['k'][I_kp]

        # Compute kp based on Elfouhaily fully developed spectrum.
        # Inverse wave age (fully developed)
        Omega_c = 0.84
        k_0 = 9.81 / model['wnd_norm'][i,j] ** 2
        # Wave phase speed (assumes deep water)
        k_p_elf = k_0 * Omega_c ** 2

        # If kp_elf > k_p_0, swell is likely present
        # If kp_elf < k_p_0, sea state is not fully developed
        k_p = np.max([k_p_0,k_p_elf])
        # do not allow peak wavelength to drop below 10 m
        k_p = np.min((k_p, 2*np.pi/10 ))
        
        Bm, B_neq, B_w, B_pc = swave_spectra.Kudry_spec_polar(
            wn["k"], 
            wn["phi"], 
            nwnd_local, 
            fetch, 
            rwnd_dir, 
            k_cut=k_l
        )

        Sm = np.where(wn["k"] > 0, Bm * wn["k"] ** -4, 0)
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
            Sm, 
            wn["k"], 
            wn["phi"], 
            nwnd_local, 
            k_p, 
            m_star=0.9
        )
        Tw = 0
        mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}

        # the effects of currents and wind anomalies on the short waves
        # are captured using transfer functions
        # the transfer functions do not consider relaxation,
        # so only apply this to short waves
        Nm = np.where(wn["k"] > 0, wn["omega"] / wn["k"] * Sm, 0)
        dN = (
                mod_transfer["ux"] * model["dudx"][i, j]
                + mod_transfer["vx"] * model["dvdx"][i, j]
                + mod_transfer["uy"] * model["dudy"][i, j]
                + mod_transfer["vy"] * model["dvdy"][i, j]
        )
        # alternations from the wind
        # this is a strange, because it has no direction,
        # but it appears to work (Kudry2005)
        # FIXME currently we have dB off
        # dB = wnd_transfer * wnd_anomaly / nwnd_mean * Bm
        N = Nm + dN  # wave action after current
        # curvature after current + wind
        # FIXME Wind transfer function off. To be consistent use 20km * 20km
        # average wind speed and direction in line 225 and turn wind transfer
        # function on.
        B_sw = np.where(wn["k"] > 0, N / wn["omega"] * wn["k"] * wn["k"] ** 4, 0)  # + dB
        B_sw[B_sw < 0] = 0

        if k_l is None:
            k_l = 10 * k_p
            k_l = _cap_merge_wavenumber(k_l, ws)

        B = swave_spectra.merge_spectra_polar(B_lw, B_sw, wn["k"], wn["phi"], k_l)


    else:
        # this creates a Kudry spectrum using LUT wind speed, direction
        # and fetch
        # the non-equilibrium part of the spectrum comes from an Elfouhaily
        # spectrum

        Bm, B_neq, B_w, B_pc = swave_spectra.Kudry_spec_polar(
            wn["k"], 
            wn["phi"], 
            nwnd_local, 
            fetch, 
            rwnd_dir, 
            k_cut=k_l
        )

        B = Bm * 1.0
        k_p = swave_spectra.spec_peak(nwnd_local, fetch)

    S = np.where(B > 0, wn["k"] ** -4 * B, 0)

    # S_q is only set (non-None) for the WW3 branch; callers should fall back
    # to S when S_q is None (i.e. q is computed the regular way)
    S_q = np.where(B_q > 0, wn["k"] ** -4 * B_q, 0) if B_q is not None else None

    # wsplt.plot_polar_spec(B_lw, wn['k'], wn['phi'], rad_lims=(0,2), vmin=0, vmax=0.0035, k_l=k_p, style=None, title='long-wave curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(B_sw, wn['k'], wn['phi'], rad_lims=(0,1250), vmin=0, vmax=0.01, style=None, title='short-wave curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(B, wn['k'], wn['phi'], rad_lims=(0,1250), vmin=0, vmax=0.01, style=None, title='merged curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(np.log10(S), wn['k'], wn['phi'], title='merged wave spectrum (wavenumber, trig)')
    # wsplt.plot_wavenumber_spectra(S, wn['k'], wn['phi'],k_p=k_p)
    # wsplt.plot_wave_breaking(S,  wn['k'], wn['phi'], nwnd_local)
    # wsplt.plot_merged_spec(B,B_lw,B_sw,k_p,wn['k'], wn['phi'])

    return B, S, S_q, k_p


def make_SAR_spectra(
    ws,
    model,
    obs_geo_trio,
    wn,
    par,
    k_r,
    fetch = None, 
    progress_bar = True,
):
    """Compute the requested SAR co-spectra, cross-spectra, MACS, and cutoff.

    Parameters
    ----------
    ws : xarray.Dataset or None
        Long-wave spectrum dataset, or ``None`` for parameterized models.
    model : dict
        Prepared scene fields, including winds, currents, and gradients.
    obs_geo_trio : ObsGeoTrio
        Sentinel-1 and companion observation geometries.
    wn : dict
        Wavenumber grid for the SAR spectrum calculation.
    par : drama.io.cfg.ConfigFile
        Configuration containing sampling, polarization, spectral, and noise
        settings.
    k_r : float
        Radar wavenumber in radians per metre.
    fetch : float, optional
        Fetch length override; defaults to the value in ``par``.
    progress_bar : bool, default=True
        Whether to show progress during the scene calculation.

    Returns
    -------
    xarray.Dataset
        Dataset containing the requested complex co-/cross-spectra, MACS,
        cutoff, and associated coordinates.

    The function samples the scene, evaluates local wave spectra and radar
    transfer functions, and assembles the L1c outputs.
    """
    
    spec_samp   = getattr(par,'spec_samp')
    lambda_max  = getattr(par,'SAR_spectra_lambda_max')
    dT          = getattr(par,'SAR_spectra_dT',0.075)
    txpol       = getattr(par,'txpol')
    rxpol       = getattr(par,'rxpolbase')
    spec_type   = getattr(par,'spec_type_imacs_cutoff')
    spec_model  = getattr(par,'spec_model')
    k_l         = getattr(par,'k_l')
    noise       = getattr(par,'SAR_spectra_noise')
    model_shp   = model["wnd_norm"].shape
    
    # record the values used, for the output attributes, saved config and report
    n, cell_size = spectral_looks(par, model)
    setattr(par,'SAR_spectra_looks',n)
    setattr(par,'SAR_spectra_dT',dT)
    setattr(par,'SAR_spectra_cell_size',cell_size)
    
    # Low-pass filter the input grids to compute the spectra (NaN-aware, so masked
    # pixels neither spread NaNs nor get filled). Not applied for the LUT (spec_samp = 1).
    valid_scene = np.isfinite(model["wnd_norm"])
    if spec_samp[0] != 1 or spec_samp[1] != 1:
        sigma = (spec_samp[0] / 3, spec_samp[1] / 3)
        w_x = tools.nan_gaussian_filter(model["wnd_norm"] * np.cos(model["wnd_dir"]), sigma=sigma, axes=(0, 1))
        w_y = tools.nan_gaussian_filter(model["wnd_norm"] * np.sin(model["wnd_dir"]), sigma=sigma, axes=(0, 1))
        model["wnd_norm"] = np.where(valid_scene, np.sqrt(w_x ** 2 + w_y ** 2), np.nan)
        model["wnd_dir"] = np.where(valid_scene, np.arctan2(w_y, w_x), np.nan)

        # filter current gradients
        for key in ("dudy", "dudx", "dvdy", "dvdx"):
            model[key] = tools.nan_gaussian_filter(model[key], sigma=sigma, axes=(0, 1))

    # set modulation transfer functions to zero
    # effectively we ignore the effect of currents on the transfer functions
    #mod_transfer['ux'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['uy'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['vx'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['vy'] = np.zeros(mod_transfer['ux'].shape)

    # Polarimetry for rotations
    rxpol, polbase = obs_tools.set_polarization(rxpol)
    
    # compute one SAR spectrum per [spec_samp] km x [spec_samp] km
    mode = getattr(par, 'mode')
    if mode in ('WV', 'WM'):
        dx, dy = 5, 5
    elif mode == 'IWS':
        dx, dy = 5, 20
    else:
        raise ValueError(f"Unsupported SAR mode: {mode}")
    wn_grid = wave_number_grids_sar(lambda_max, dx=dx, dy=dy)
    kshp = wn_grid["k"].shape
    
    # az and grg grid for averaged spectra
    az      = model['az']
    grg     = model['grg']
    daz     = az[1]-az[0]
    dgrg    = grg[1]-grg[0]
    az_ds   = az[::spec_samp[0]] + spec_samp[0]*daz/2
    grg_ds  = grg[::spec_samp[1]] + spec_samp[1]*dgrg/2
    mshp    = (az_ds.shape[0], grg_ds.shape[0])
    
    incidence = np.stack((
        obs_geo_trio.sentinel1.inc_m[0][::int(spec_samp[1])],
        obs_geo_trio.concordia.inc_b[0][::int(spec_samp[1])],
        obs_geo_trio.discordia.inc_b[0][::int(spec_samp[1])]), axis=-1)
    
    # This is the squint angle of the physical receiver
    bist_ang = np.stack((
        np.zeros_like(obs_geo_trio.concordia.bist_ang[0][::int(spec_samp[1])]), 
        obs_geo_trio.concordia.bist_ang[0][::int(spec_samp[1])],
        obs_geo_trio.discordia.bist_ang[0][::int(spec_samp[1])]), axis=-1)
    
    # This is the orientation of the [az,grg] grid wrt to North
    phi_r = model['phi_r'][::int(spec_samp[0]),::int(spec_samp[1])]
    
    # This is the squint angle of the monstatic equivalent
    u           = np.sin(obs_geo_trio.concordia.inc_m) + np.cos(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b)
    me_ang_ha   = np.arctan2(np.sin(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b), u)
    u           = np.sin(obs_geo_trio.discordia.inc_m) + np.cos(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b)
    me_ang_hb   = np.arctan2(np.sin(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b), u)
    me_ang      = np.stack((
                    np.zeros_like(me_ang_ha), 
                    me_ang_ha,
                    me_ang_hb), axis=-1).squeeze()
    me_ang      = me_ang[::int(spec_samp[1]),:]
    
    # For debugging
    # print('az: ',az.shape)
    # print('az_ds: ',az_ds.shape)
    # print('grg: ',grg.shape)
    # print('grg_ds: ',grg_ds.shape)
    # print('inc: ',obs_geo_trio.concordia.inc_m[0].shape)
    # print('inc_ds: ',incidence[:,0].shape)
    
    # Save kx and ky as sorted vectors
    kx = np.sort(wn_grid['k_x'],axis=1)[0,:]
    ky = np.sort(wn_grid['k_y'],axis=0)[:,0]
    
    wn_grid['kx_vec'] = kx
    wn_grid['ky_vec'] = ky
    pg = progress_bar

    listsat = ("S1", "HA", "HB")
    # centre pixel of each output cell
    ci = np.minimum(np.arange(0, model_shp[0], spec_samp[0]) + spec_samp[0] // 2, model_shp[0] - 1)
    cj = np.minimum(np.arange(0, model_shp[1], spec_samp[1]) + spec_samp[1] // 2, model_shp[1] - 1)
    lon = np.zeros(mshp)
    lat = np.zeros(mshp)
    if 'longitude' in model.keys():
        lon = np.asarray(model['longitude'])[np.ix_(ci, cj)].copy()
    if 'latitude' in model.keys():
        lat = np.asarray(model['latitude'])[np.ix_(ci, cj)].copy()
    
    spec_out = xr.Dataset(
        data_vars={
            'cospec_r': (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32)),
            'cospec_i': (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32)),
            'crspec_r': (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32)),
            'crspec_i': (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32)),
            'rmacs': (('az','grg','sat','pol'), np.full((mshp[0],mshp[1],3,2), np.nan, dtype=np.float32)),
            'imacs': (('az','grg','sat','pol'), np.full((mshp[0],mshp[1],3,2), np.nan, dtype=np.float32)),
            'cutoff': (('az','grg','sat','pol'), np.full((mshp[0],mshp[1],3,2), np.nan, dtype=np.float32)),
            # 'Hs': (('az','grg'),  np.zeros((mshp[0],mshp[1])))
        },
        coords={
            'az': az_ds,
            'grg': grg_ds,
            'sat': ['S1', 'HA', 'HB'],
            'pol': ['m', 'M'],
            'kx': kx,
            'ky': ky,
            'latitude': (('az', 'grg'), lat),
            'longitude': (('az', 'grg'), lon),
            'inc': (('grg', 'sat'), incidence),
            'phi_s': (('grg', 'sat'), -bist_ang),
            'phi_s_me': (('grg', 'sat'), -me_ang),
            "phi_r": (("az","grg"), phi_r),
        }
    )
    
    if noise:
        spec_out['cospec_std']  = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))
        spec_out['crspec_std']  = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))
    
    if getattr(par,'save_noise_free_icsm',False):
        spec_out['cospec_r_nf'] = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))
        spec_out['cospec_i_nf'] = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))
        spec_out['crspec_r_nf'] = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))
        spec_out['crspec_i_nf'] = (('az','grg','sat','pol','kx','ky'), np.full((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]), np.nan, dtype=np.float32))

    tools.print_info_spec(spec_type)

    if spec_model == 'WW3' and 'lat' not in ws.dims and 'lat' in ws.coords:
        interp = SpectralInterpolator(ws, k=3)
    
    # look in two directions through the scene
    for j in tools.progress(0, model_shp[1], step=spec_samp[1], progress_bar=pg): # this goes through the 'x-direction' (range)

        # centre pixel of the cell in range
        jc = min(j + spec_samp[1] // 2, model_shp[1] - 1)

        # observation geometry
        obs_geo_c_angles_j = obs_geo_trio.concordia.get_angles_at_index([0, jc]) 
        obs_geo_d_angles_j = obs_geo_trio.discordia.get_angles_at_index([0, jc])
        
        inc_tx      = obs_geo_c_angles_j.inc_m
        inc_rxc     = obs_geo_c_angles_j.inc_b
        inc_rxd     = obs_geo_d_angles_j.inc_b
        bist_c      = obs_geo_c_angles_j.bist_ang
        bist_d      = obs_geo_d_angles_j.bist_ang
        S1_angles   = ObsGeoAngles(inc_tx, inc_tx, 0)
        HA_angles   = ObsGeoAngles(inc_tx, inc_rxc, bist_c)
        HB_angles   = ObsGeoAngles(inc_tx, inc_rxd, bist_d)

        # rotations for cutoff computations (heading satellite)
        vtx_h, wts_h = rotation_cutoff(HA_angles, wn_grid)

        # rotations for cutoff computations (trailing satellite)
        vtx_t, wts_t = rotation_cutoff(HB_angles, wn_grid)

        for i in range(0, model_shp[0], spec_samp[0]):  # this goes through the 'y-direction' (azimuth)

            # centre pixel of the cell in azimuth
            ic = min(i + spec_samp[0] // 2, model_shp[0] - 1)

            # Skip cells whose centre pixel is masked in the input scene (outputs stay NaN)
            if not valid_scene[ic, jc]:
                continue

            rwnd_dir    = model["wnd_dir"][ic, jc]
            nwnd_local  = model["wnd_norm"][ic, jc]

            # This computes a local wind-wave spectrum for SAR transfer function
            # The wind-wave spectrum S_ku is computed on a logarithmic wave number grid
            _, S_ku, _, k_p = compute_spec(
                ws, 
                wn, 
                model, 
                model_shp, 
                spec_type, 
                spec_model, 
                (ic, jc), 
                fetch=fetch, 
                k_l=k_l)
            
            # This computes the 'resolved' wave spectrum on a Cartesian grid
            # To this wave spectrum the SAR spectral transfer functions will be applied
            if (spec_type == "SWAN_noneq" or spec_type == "Elf_noneq") and spec_model != "WW3":
                ws_dir = (90 - (ws.dir - 180)) % 360
                # # on this grid the SAR spectrum is computed
                # get long-wave spectrum as the average of
                spec_count = 0
                E = np.zeros(ws.efth[0, jc + ic * model_shp[1], :, :].shape)
                # These loops add up the spectra over the region designated by spec_samp and averages them
                # This can probably be done more efficiently
                # FIXME: we make the odd/even spec_samp to odd filter length (so creates overlap)
                for ja in range(jc - int(spec_samp[1] / 2), jc + int(spec_samp[1] / 2) + 1):
                    for ia in range(ic - int(spec_samp[0] / 2), ic + int(spec_samp[0] / 2) + 1):
                        if np.logical_and(ja > -1, ja < model_shp[1]):
                            if np.logical_and(ia > -1, ia < model_shp[0]):
                                # masked pixels do not contribute to the cell average
                                if not valid_scene[ia, ja]:
                                    continue
                                E_temp = ws.efth[0, ja + ia * model_shp[1], :, :]
                                E_temp = np.array(E_temp.values)
                                if not np.all(np.isfinite(E_temp)):
                                    continue
                                E = E + E_temp
                                spec_count = spec_count + 1
                if spec_count == 0:
                    continue
                E = E / spec_count
                S = spectral_conv.SWAN2Cartesian(
                    E, 
                    ws.freq.values, 
                    ws_dir.values, 
                    wn_grid["k_x"],
                    wn_grid["k_y"], 
                    wn_grid["dks"]
                )
                S[0, 0] = 0
            
            elif spec_type == "WW3" or spec_type == "Elf_noneq":
                # # on this grid the SAR spectrum is computed
                # get long-wave spectrum as the average of
                spec_count = 0
                ws_dir = (90 - (ws.dir - 180)) % 360
                
                E = np.zeros((ws.freq.values.shape[0],ws.dir.values.shape[0]))
                # These loops add up the spectra over the region designated by spec_samp and averages them
                # This can probably be done more efficiently
                # FIXME: we make the odd/even spec_samp to odd filter length (so creates overlap)
                for ja in range(jc - int(spec_samp[1] / 2), jc + int(spec_samp[1] / 2) + 1):
                    for ia in range(ic - int(spec_samp[0] / 2), ic + int(spec_samp[0] / 2) + 1):
                        if np.logical_and(ja > -1, ja < model_shp[1]):
                            if np.logical_and(ia > -1, ia < model_shp[0]):
                                # masked pixels do not contribute to the cell average
                                if not valid_scene[ia, ja]:
                                    continue
                                if 'ws_station' in model:
                                    # Sparse scene (spec_samp = [1, 1]): the cell's own station
                                    E_temp = ws.efth.sel(station=model['ws_station'][ia, ja]).values
                                elif 'lat' in ws.dims:
                                    E_temp = ws.efth.sel(lat=model['lat'][ia,ja], lon=model['lon'][ia,ja], method='nearest').values
                                elif 'lat' in ws.coords:
                                    E_temp = interp(model['lat'][ia, ja].item(),model['lon'][ia, ja].item())
                                else:
                                    raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
                                if not np.all(np.isfinite(E_temp)):
                                    continue
                                E = E + E_temp
                                spec_count = spec_count + 1
                if spec_count == 0:
                    continue
                E = E / spec_count
                ws_dir_cell = ws_dir.values
                if 'ws_station' in model:
                    # rotate into the cell's radar frame (no wrap: the conversion uses the first direction step)
                    ws_dir_cell = ws_dir_cell + np.degrees(model['rot_angle'][ic, jc])
                S = spectral_conv.SWAN2Cartesian(
                    E,
                    ws.freq.values,
                    ws_dir_cell,
                    wn_grid["k_x"],
                    wn_grid["k_y"],
                    wn_grid["dks"]
                )
                S[0, 0] = 0
            else:
                dphi    = np.angle(np.exp(1j * (wn_grid["phi"] - rwnd_dir)))
                k       = wn_grid["k"]
                elf     = (swave_spectra.DandP_spread(k, dphi, nwnd_local, fetch) * swave_spectra.elfouhaily(k, nwnd_local, fetch) / k)
                S       = np.where(k > 0, elf, 0)


            # scaling to work with Fourier transforms
            # S = S * dks * dks * numberofk * numberofk
            S = S * wn_grid["dks"] * kshp[0] * kshp[1]
            # dks is already the two-dimensional cell size

            # Output cell indices
            ii = i // spec_samp[0]
            jj = j // spec_samp[1]

            # Resolved wave spectrum
            wn_grid["S"] = S
            # Wind-wave spectrum for transfer functions
            wn["S"] = S_ku
            # This function computes the polarimetric transfer functions, the cross-covariance functions and eventually the spectra
            cospec_tmp, crspec_tmp, cospec_tmp_std, crspec_tmp_std, cospec_tmp_nf, crspec_tmp_nf = SAR_model.run_spectra_SWB(
                obs_geo_trio,
                inc_tx, 
                wn_grid,
                wn, 
                nwnd_local,
                rwnd_dir, 
                n,
                k_r,
                k_p,
                cross=True,
                noise=noise,
                nord=4,
                pol=txpol,
                polbase=rxpol,
                short_wave_spec_type='polar',
                dT=dT)

            # print(f"Memory usage line 935 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")

            # store co-spectra and cross-spectra
            for sat in cospec_tmp.keys():
                for pol in cospec_tmp[sat].keys():
                    
                    # PC: We use m/M for everything, with the understanding that m=H and M=V for S1
                    pol_ = pol
                    if pol == 'H':
                        pol_ = 'm'
                    if pol == 'V':
                        pol_ = 'M'
                    
                    # co-spectra
                    # co_spec[sat][pol][ii, jj, :, :] = cospec_tmp[sat][pol][:, :]
                    spec_out['cospec_r'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.real(np.fft.fftshift(cospec_tmp[sat][pol])).T
                    spec_out['cospec_i'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.imag(np.fft.fftshift(cospec_tmp[sat][pol])).T
                    if noise:
                        spec_out['cospec_std'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.fft.fftshift(cospec_tmp_std[sat][pol]).T
                    
                    # cr-spectra
                    # cr_spec[sat][pol][ii, jj, :, :] = crspec_tmp[sat][pol][:, :]
                    spec_out['crspec_r'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.real(np.fft.fftshift(crspec_tmp[sat][pol])).T
                    spec_out['crspec_i'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.imag(np.fft.fftshift(crspec_tmp[sat][pol])).T
                    if noise:
                        spec_out['crspec_std'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.fft.fftshift(crspec_tmp_std[sat][pol]).T
                    
                    if getattr(par,'save_noise_free_icsm',False):
                        spec_out['cospec_r_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.real(np.fft.fftshift(cospec_tmp_nf[sat][pol])).T
                        spec_out['cospec_i_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.imag(np.fft.fftshift(cospec_tmp_nf[sat][pol])).T
                        spec_out['crspec_r_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.real(np.fft.fftshift(crspec_tmp_nf[sat][pol])).T
                        spec_out['crspec_i_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.imag(np.fft.fftshift(crspec_tmp_nf[sat][pol])).T

                    # plot for debugging
                    # wsplt.plot_sar_spec(spec_out,'crspec_r',ii,jj,sat,pol_)

            # cut-off and macs
            dic_angles = {"S1": S1_angles, "HA": HA_angles, "HB": HB_angles}
            for sat in listsat:
                if sat == 'S1':
                    _vtx = np.zeros((3, 3))
                    _wts = np.zeros((3, 3))
                elif sat == 'HA':
                    _vtx = vtx_h
                    _wts = wts_h
                elif sat == 'HB':
                    _vtx = vtx_t
                    _wts = wts_t
                else:
                    logger.error(f"Unknown satellite name {sat}")
                
                # Get MACS and cutoff from cross-spec
                for pol in crspec_tmp[sat].keys():
                    
                    # PC: We use m/M for everything, with the understanding that m=H and M=V for S1
                    pol_ = pol
                    if pol == 'H':
                        pol_ = 'm'
                    if pol == 'V':
                        pol_ = 'M'
                    
                    wn_grid["S"] = crspec_tmp[sat][pol]
                    _res = SAR_model.cutoff_and_macs(
                        wn_grid, 
                        dic_angles[sat],
                        compute_macs=True,
                        compute_cutoff=True,
                        vtx=_vtx, 
                        wts=_wts)
                    
                    # cutoff[sat][pol][ii, jj], macs[sat][pol][ii, jj] = _res
                    spec_out['rmacs'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.real(_res[1])
                    spec_out['imacs'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = np.imag(_res[1])
                    spec_out['cutoff'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] = _res[0]
                    
                    # Mask the ICSM
                    if getattr(par,'compress_icsm',False):
                        # Mask for removing values beyond 3x cutoff wn
                        mask = np.fft.fftshift(_res[2]).T
                        
                        spec_out['cospec_r'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]    *= mask
                        spec_out['cospec_i'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]    *= mask
                        spec_out['cospec_std'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]  *= mask
                        spec_out['crspec_r'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]    *= mask
                        spec_out['crspec_i'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]    *= mask
                        spec_out['crspec_std'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}]  *= mask
                        
                        if getattr(par,'save_noise_free_icsm',False):
                            spec_out['cospec_r_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] *= mask
                            spec_out['cospec_i_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] *= mask
                            spec_out['crspec_r_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] *= mask
                            spec_out['crspec_i_nf'].isel(az=ii,grg=jj).loc[{'sat':sat, 'pol':pol_}] *= mask
                    
            if 'longitude' in model.keys():
                lon[ii, jj] = model['longitude'][ic, jc]
            if 'latitude' in model.keys():
                lat[ii, jj] = model['latitude'][ic, jc]
            
            # Free up memory    
            wn_grid.pop("S", None)
            wn.pop("S", None)
            del cospec_tmp
            del crspec_tmp
            del cospec_tmp_std
            del crspec_tmp_std
            del cospec_tmp_nf
            del crspec_tmp_nf
            gc.collect()
            # libc.malloc_trim(0)
            
            # swh[ii, jj] = compute_swh(wn_grid)

            # For debugging
            # Plot MACS phase vs EFTH
            # phi_macs_S1 = np.angle(macs['S1']['H'][ii, jj])
            # phi_macs_HA = np.angle(macs['HA']['M'][ii, jj])
            # phi_macs_HB = np.angle(macs['HB']['M'][ii, jj])
            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9), plotVec=phi_macs_S1)
            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9), plotVec=phi_macs_HA)
            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9), plotVec=phi_macs_HB)

    # Update swh and downsampled lat/lon coords
    # spec_out["Hs"]        = (('az','grg'), swh)
    spec_out["latitude"]  = (('az','grg'), lat)
    spec_out["longitude"] = (('az','grg'), lon)
    
    # print(f"Memory usage line 1059 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")
    
    return spec_out

def spectrum_short_waves_local(
    wnd_norm: float,
    phi_w: float,
    lambda_min: float,
    lambda_max: float,
    n_k: int,
    fetch = 100e3,
):
    """Get reference spectrum from SWAN or other implemented model
    Parameters:
    -----------
    wnd_norm: float
        local wind speed
    phi_w: float
        local wind dir (radians)
    lambda_min: float
        minimal wavelength value
    lambda_max: float
        maximal wavelength value
    n_k: int
        Number of wavelength for the spectrum
    fetch: float
        Length of fetch in m


    """
    
    wave_number = wave_number_grids_polar(lambda_min, lambda_max, n_k)

    wave_number["phi_w"] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    
    Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec_polar(
        wave_number["k"], wave_number["phi"], wnd_norm, fetch, phi_w
    )
    Sm = np.where(wave_number["k"] > 0, Bm * wave_number["k"] ** -4, 0)
    
    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
        Sm, wave_number["k"], wave_number["phi"], wnd_norm, fetch, m_star=0.9
    )
    Tw=0

    mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}
    return mod_transfer, wave_number

def spectrum_short_waves(
    model: dict,
    lambda_min: float,
    lambda_max: float,
    n_k: int,
    fetch: float = 100e3,
):
    """Build the mean-wind short-wave spectrum and its modulation functions.

    Parameters
    ----------
    model : dict
        Scene fields containing horizontal wind components and wind speed.
    lambda_min : float
        Minimum wavelength in metres for the spectral grid.
    lambda_max : float
        Maximum wavelength in metres for the spectral grid.
    n_k : int
        Number of wavenumber samples on one side of the polar grid.
    fetch : float, default=100000
        Fetch length in metres used by the short-wave model.

    Returns
    -------
    tuple[dict, dict]
        Short-wave modulation transfer functions and the wavenumber grid.

    The function evaluates a reference short-wave spectrum at mean scene wind
    and derives current-modulation transfer functions for later pixel runs.
    """

    # mean wind direction
    # scene size cannot be too big
    wave_number = wave_number_grids_polar(lambda_min, lambda_max, n_k)
    phi_w = np.arctan2(np.mean(model["wnd_v"]), np.mean(model["wnd_u"]))

    wave_number["phi_w"] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    U_mean = np.nanmean(model["wnd_norm"])
    Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec_polar(
        wave_number["k"], wave_number["phi"], U_mean, fetch, phi_w
    )
    Sm = np.where(wave_number["k"] > 0, Bm * wave_number["k"] ** -4, 0)
    # Nm = np.where(wave_number['k'] > 0,
    #                  wave_number['omega'] / wave_number['k'] * Bm, 0)

    # significant wave height (just for checking)
    #Hs = 4 * np.sqrt(np.sum(Sm * wave_number['dks']))

    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
        Sm, 
        wave_number["k"], 
        wave_number["phi"], 
        U_mean, 
        k_p, 
        m_star=0.9
    )
    Tw=0

    mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}
    return mod_transfer, wave_number

def hs_fetch_from_spec(ws,lat,lon,wind):

    print("Wind: ", wind)

    ws_test = ws.sel(lat=lat, lon=lon, method='nearest')
    freq = ws_test.freq.values
    theta = ws_test.dir.values

    max_val = ws_test.efth.max().item()
    flat_index = ws_test.efth.argmax().item()
    i, j = np.unravel_index(flat_index, ws_test.efth.shape)
    coords = {dim: ws_test[dim][idx].item() for dim, idx in zip(ws_test.dims, (i, j))}

    print("Max value:", max_val)
    print("At coordinates:", coords)

    lambda_max = 9.81/(2*np.pi*coords['freq']**2)
    omega_max = 2*np.pi*coords['freq']

    print("Lambda max: ", lambda_max)
    print("Omega max: ", omega_max)

    # Estimate the fetch
    omega_n = omega_max * wind / 9.81
    omega0 = 15
    q = -0.275
    fetch_n = (omega_n/omega0)**(1/q)
    fetch = (fetch_n*wind**2)/9.81

    print("Fetch: ", fetch)

    # Significant wave height
    E  = ws_test.efth.values * 10
    # int r * dtheta
    ef = trapezoid(freq[:, np.newaxis] * E, theta, axis=1)
    m0 = trapezoid(ef, freq)
    Hs = 4 * np.sqrt(m0)

    print("Significant wave height: ", Hs)
    
    
    return Hs, fetch

# This interpolates ungridded WW3 wave spectra
class SpectralInterpolator:
    def __init__(self, ws, k=4):
        """
        Parameters
        ----------
        ws : xarray.Dataset
            Dataset containing:
                - ws.lat
                - ws.lon
                - ws.efth(station, ...)
        k : int
            Number of nearest neighbors to use.
        """
        self.ws = ws
        self.k = k

        coords = np.column_stack([
            ws.lat.values,
            ws.lon.values
        ])

        self.tree = cKDTree(coords)

    def __call__(self, lat, lon):
        """
        Interpolate efth at (lat, lon).

        Returns
        -------
        np.ndarray
            Interpolated spectrum.
        """
        d, idx = self.tree.query([lat, lon], k=self.k)

        # Handle k=1 case
        d = np.atleast_1d(d)
        idx = np.atleast_1d(idx)

        # Exact station match
        if np.any(d < 1e-12):
            return self.ws.efth.isel(
                station=idx[np.argmin(d)]
            ).values

        # Inverse-distance weights
        w = 1.0 / d
        w /= w.sum()

        efth = self.ws.efth.isel(station=idx)

        # Broadcast weights across all non-station dimensions
        weight_shape = (len(w),) + (1,) * (efth.ndim - 1)

        return (efth * w.reshape(weight_shape)).sum(
            dim="station"
        ).values