import logging
from collections import namedtuple
from typing import Tuple, Optional
import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import convolve2d
import xarray as xr
from scipy.spatial import cKDTree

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
import stereoid.oceans.visualization.wave_spectra_plot as wsplt

import psutil
import os

process = psutil.Process(os.getpid())

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])
G = 9.81


def conv2(x, y, mode='same'):
    return np.rot90(convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)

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
    k = 10 ** np.linspace(np.log10(k_min), np.log10(k_max), n_k)

    # directions
    nphi = 72
    phi = np.linspace(-np.pi, np.pi, nphi)

    # angular velocity
    omega = np.where(k > 0, np.sqrt(G * k), 0)

    # resolution
    dk = np.gradient(k)
    dphi = 2 * np.pi / nphi * np.ones(len(phi))

    return {"k": k,
            "omega": omega, "phi": phi, "dk": dk, "dphi": dphi}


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
    dk = np.gradient(k_x, 1)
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


def wave_number_grids_sar(scene_size: int, dx: Optional[float] = 5,
                          dy: Optional[float] = 5):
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
    
    if np.min(kx) != np.max(kx):
        idx = np.argmin(kx)
        kx = np.delete(kx,idx)
        Nx = len(kx)
    if np.min(ky) != np.max(ky):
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


def rotation_cutoff(HX_angles, wn_grid: dict
                    ) -> Tuple[np.ndarray, np.ndarray]:
    alpha_rot = np.arctan2(np.sin(HX_angles.bist_ang) * np.sin(HX_angles.inc_b),
                              np.sin(HX_angles.inc_m) + np.cos(HX_angles.bist_ang) * np.sin(HX_angles.inc_b))
    xy, uv = obs_tools.compute_rotation(alpha_rot, wn_grid)
    vtx, wts = griddata_step1(xy, uv)
    return vtx, wts


def compute_swh(grid_wn: dict) -> float:
    
    # FIXME: i think this grid is the SAR wn grid, not the wave spectrum
    dkx = grid_wn["k_x"][0, 1] - grid_wn["k_x"][0, 0]
    dky = grid_wn["k_y"][1, 0] - grid_wn["k_x"][0, 0]
    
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
    mod_transfer: dict, 
    ind: tuple, 
    fetch: Optional[float] = 100e3,
    swell: Optional[bool] = False,
    short_wave_spec_type: Optional[str] = 'polar',
    k_l: Optional[float] = None
):
    """
    Compute spectrum
    Parameters:
    ----------
    ws: wavespectrum
        Wavespectrum from model or None 
    wn: dict
        Wave number grid for the SAR computation
    model: dict
        Input OGCM model (wnd_norm, wnd_dir, wnd_anomaly, dudx, dvdx, dudy,
                          dvdy)
    SHP: list
        model shape
    spec_type: str
       spec_type (SWAN_noneq or Elf_noneq or LUT)
    mod_transfer: dict
        Transfer function (ux, vx, uy, vy)
    ind: list
        indice i, j in the model 
    fetch = 100e3: float
        fetch distance in m
    swell = False: bool
        Set if Swell should be computed
    k_l = None: float
        Separating wave number for merging the long and short wave spectra.
    Returns:
    -------
    [float, float]
        B, S
    """
    
    # Local wind
    # nwnd_mean = np.mean(model["wnd_norm"])
    # wnd_dir_mean = np.mean(model["wnd_dir_mean"])
    i, j = ind
    nwnd_local = model["wnd_norm"][i, j]
    rwnd_dir = model["wnd_dir"][i, j]
    
    # long-wave spectrum
    # I think this should work, but be careful
    # TO DO check
    
    Kudry = swave_spectra.Kudry_spec
    Kudry_polar = swave_spectra.Kudry_spec_polar
    if spec_type == "SWAN_noneq" or spec_type == "Elf_noneq" or spec_type == "WW3":
        if ws is None:
            S_lw = 0  # this is going to screw us
            print("SWAN wave spectrum not found!")
        elif spec_model == "WW3":
            # ws_dir = 90 - (ws.dir - 180)
            # ws_dir = (270 - ws.dir) % 360
            ws = ws.assign_coords({"dir": (270 - ws.dir) % 360})
            ws = ws.sortby("dir")
            ws_dir = ws.dir
            if 'lat' in ws.dims:
                E = ws.efth.sel(lat=model['lat'][i,j], lon=model['lon'][i,j], method='nearest').values
            elif 'lat' in ws.coords:
                # E = ws.efth.isel(station=((ws.lat - model['lat'][i,j])**2 + (ws.lon - model['lon'][i,j])**2).argmin().item()).values
                interp = SpectralInterpolator(ws, k=3)
                E = interp(model['lat'][i, j].item(),model['lon'][i, j].item())
            else:
                raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
            
            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9), plotVec=rwnd_dir)
            
            if np.any(np.isnan(E)):
                S_lw = np.nan * np.ones((len(wn["phi"]),len(wn["k"])))
                # B_lw = np.nan * np.ones((len(wn["phi"]),len(wn["k"])))
            else:
                if short_wave_spec_type == 'polar':
                    S_lw = spectral_conv.SWAN2Polar(E, ws.freq.values, ws_dir.values, wn["k"], wn["phi"])
                else:
                    S_lw = spectral_conv.SWAN2Cartesian(E, ws.freq.values, ws_dir.values, wn["k_x"], wn["k_y"], wn["dks"])
        else:
            ws_dir = 90 - (ws.dir - 180)
            E = ws.efth[0, j + i * SHP[1], :, :]
            E = np.array(E.values)
            if short_wave_spec_type == 'polar':
                S_lw = spectral_conv.SWAN2Polar(
                    E, ws.freq.values, ws_dir.values, wn["k"], wn["phi"]
                )
            else:
                S_lw = spectral_conv.SWAN2Cartesian(
                    E, ws.freq.values, ws_dir.values, wn["k_x"], wn["k_y"], wn["dks"]
                )
        B_lw = wn["k"] ** 4 * S_lw
    
    

    if swell is True:
        logger.info("Warning swell currently not added to wave " "spectrum!")

    # if np.any(np.isnan(S_lw)):
    #     B = np.nan * np.ones((len(wn["phi"]),len(wn["k"])))
    #     S = np.nan * np.ones((len(wn["phi"]),len(wn["k"])))
    
    else:
        # short-wave spectrum
        if spec_type == "SWAN_noneq" or spec_type == "WW3":
            # here we create a local short-wave spectrum which is not altered by
            # currents
            # it requies local wind speed and direction
            # the non-equilibrium part for the energy balance comes from SWAN's
            # long waves
            if short_wave_spec_type == 'polar':
                Bm, B_neq, B_w, B_pc = Kudry_polar(
                    wn["k"], wn["phi"], nwnd_local, 0, rwnd_dir, S=S_lw, k_cut=k_l
                )
            else:
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn["k_x"], wn["k_y"], nwnd_local, 0, rwnd_dir, wn["dks"], S=S_lw, k_cut=k_l
            )   

            # FIXME: we simply override the transfer functions for now
            # the if-statement ensures the mod-transfers are not overriden for the wave spectra, which we forced to be zero
            Sm = np.where(wn["k"] > 0, Bm * wn["k"] ** -4, 0)
            if np.mean(mod_transfer["ux"]) != 0: # not sure why we needed this
                if short_wave_spec_type == 'polar':
                    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
                        Sm, wn["k"], wn["phi"], nwnd_local, fetch, m_star=0.9
                    )
                    # FIXME: wind transfer functions set to zero (not used anyway)
                    Tw = 0

                else:
                    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
                    Sm, wn["k_x"], wn["k_y"], nwnd_local, fetch, m_star = 0.9
                    )
                    Tw = hr_var.Johannessen2005_wind(
                    wn["k_x"], wn["k_y"], nwnd_local, rwnd_dir, m_star = 0.9
                    )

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

            # the long waves of SWAN are merged with the short waves
            # FIXME: these if-statements are a bit excessive, shorten
            # I_kp = np.argmax(S_lw)
            if short_wave_spec_type == 'polar':
                # # this is a bit ugly
                # k_temp, phi_temp = np.meshgrid(wn["k"], wn["phi"])
                # k_p=k_temp.ravel()[I_kp]
                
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
                
                # if k_p < 2*np.pi/60:
                #     print('Warning: Peak wavelength is over 60m, likely caused by swell. Trying again in sub-60m regime.')
                #     # Make everything longer than 60 m zero to be safe
                #     Sk_lw = np.where(wn["k"] > 2*np.pi/60, Sk_lw, 0.0)
                #     I_kp = np.argmax(Sk_lw)
                #     k_p = wn['k'][I_kp]
                
                # do not allow peak wavelength to drop below 10 m
                k_p=np.min((k_p, 2*np.pi/10 ))
                
                k_l = 10*k_p # default
                # k_l = 4*k_p
                
                # if 2*np.pi/k_p < 50:
                #     # k_l = 10 * k_p
                #      k_l = 5 * k_p
                # else:
                #     k_l = 5 * k_p
                    
                B = swave_spectra.merge_spectra_polar(B_lw, B_sw, wn["k"], wn["phi"],k_l)
                
            else:
                # not really sure why we are still computing this, 'k' is available
                k_p = np.sqrt(
                    wn["k_x"].ravel()[I_kp] ** 2 + wn["k_y"].ravel()[I_kp] ** 2
                )
                k_p=np.min((k_p, 2*np.pi/10 )) # do not allow peak wavelength to drop below 10 m
                
                if 2*np.pi/k_p < 50:
                    k_l = 10 * k_p
                else:
                    k_l = 5 * k_p
                
                B = swave_spectra.merge_spectra(B_lw, B_sw, wn["k_x"], wn["k_y"],k_l)

        elif spec_type == 'Elf_noneq':
            # FIXME we don't need these two variables if we are not going to use dB
            # wnd_anomaly = model["wnd_anomaly"][i, j]
            # wnd_transfer = mod_transfer["wnd"]

            # this creates a mean Kudry spectrum using local wind speed
            # and direction
            # the non-equilibrium part of the spectrum comes from a mean
            # Elfouhaily spectrum
            if short_wave_spec_type == 'polar':
                Bm, B_neq, B_w, B_pc = Kudry_polar(
                    wn["k"], wn["phi"], nwnd_local, fetch, rwnd_dir, k_cut=k_l
                )
            else:
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn["k_x"], wn["k_y"], nwnd_local, fetch, rwnd_dir, wn["dks"], k_cut=k_l
                )

            # FIXME: we simply override the transfer functions for now
            # the if-statement ensures the mod-transfers are not overriden for the wave spectra, which we forced to be zero
            Sm = np.where(wn["k"] > 0, Bm * wn["k"] ** -4, 0)
            if np.mean(mod_transfer["ux"]) != 0:
                if short_wave_spec_type == 'polar':
                    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
                        Sm, wn["k"], wn["phi"], nwnd_local, fetch, m_star=0.9
                    )
                    # FIXME: wind transfer functions set to zero (not used anyway)
                    Tw = 0

                else:
                    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
                        Sm, wn["k_x"], wn["k_y"], nwnd_local, fetch, m_star=0.9
                    )
                    Tw = hr_var.Johannessen2005_wind(
                        wn["k_x"], wn["k_y"], nwnd_local, rwnd_dir, m_star=0.9
                    )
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

            # the long waves of SWAN are merged with the short waves
            # I_kp = np.argmax(S_lw)
            if short_wave_spec_type == 'polar':
                # this is a bit ugly
                # k_temp, phi_temp = np.meshgrid(wn["k"], wn["phi"])
                # k_p = k_temp.ravel()[I_kp]
                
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
                
                k_p=np.min((k_p, 2*np.pi/10 )) # do not allow peak wavelength to drop below 10 m
                
                if 2*np.pi/k_p < 50:
                    k_l = 10 * k_p
                else:
                    k_l = 5 * k_p
                    
                B = swave_spectra.merge_spectra_polar(B_lw, B_sw, wn["k"], wn["phi"], k_l)
            
            else:
                # not really sure why we are still computing this, 'k' is available
                k_p = np.sqrt(
                    wn["k_x"].ravel()[I_kp] ** 2 + wn["k_y"].ravel()[I_kp] ** 2
                )
                k_p=np.min((k_p, 2*np.pi/10 )) # do not allow peak wavelength to drop below 10 m
                 
                if 2*np.pi/k_p < 50:
                    k_l = 10 * k_p
                else:
                    k_l = 5 * k_p
                    
                B = swave_spectra.merge_spectra(B_lw, B_sw, wn["k_x"], wn["k_y"], k_l)
        else:
            # this creates a Kudry spectrum using LUT wind speed, direction
            # and fetch
            # the non-equilibrium part of the spectrum comes from an Elfouhaily
            # spectrum

            if short_wave_spec_type == 'polar':
                Bm, B_neq, B_w, B_pc = Kudry_polar(
                    wn["k"], wn["phi"], nwnd_local, fetch, rwnd_dir, k_cut=k_l
                )
            else:
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn["k_x"], wn["k_y"], nwnd_local, fetch, rwnd_dir, wn["dks"], k_cut=k_l
                )
            B = Bm * 1.0

        S = np.where(B > 0, wn["k"] ** -4 * B, 0)
        
    # wsplt.plot_polar_spec(B_lw, wn['k'], wn['phi'], rad_lims=(0,2), vmin=0, vmax=0.0035, k_l=k_p, style=None, title='long-wave curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(B_sw, wn['k'], wn['phi'], rad_lims=(0,1250), vmin=0, vmax=0.01, style=None, title='short-wave curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(B, wn['k'], wn['phi'], rad_lims=(0,1250), vmin=0, vmax=0.01, style=None, title='merged curvature spectrum (wavenumber, trig)')
    # wsplt.plot_polar_spec(np.log10(S), wn['k'], wn['phi'], title='merged wave spectrum (wavenumber, trig)')
    # wsplt.plot_wavenumber_spectra(S, wn['k'], wn['phi'],k_p=k_p)
    # wsplt.plot_wave_breaking(S, k[0,:], phi[:,0], nwnd_local)
    
    return B, S


def make_SAR_spectra(
    ws,
    model,
    obs_geo_trio,
    mod_transfer,
    wn,
    par,
    k_r,
    fetch = None, 
    progress_bar = True,
):
    """
    Compute co-spectrum and cross spectrum, imacs and cut-off
    Parameters:
    ----------
    ws: wavespectrum
        Wavespectrum from model or None 
    model: dict
        Input OGCM model (wnd_norm, wnd_dir, wnd_anomaly, dudx, dvdx, dudy,
                          dvdy)
    obs_geo_trio: ObsGeoTrio
        Geometry angles
    mod_transfer: dict
        Transfer function (ux, vx, uy, vy)
    wn: dict
        Wave number grid for the SAR computation
    spec_samp: list
        Sub sampling for spectrum computation (int, int)
    lambda_max: float
        Max wavelength for SAR spectrum computation
    n: int
        Number of wavelength for the SAr spectrum
    pol = 'V': str
        Polarization labeling for Sentinel
    rxpol = "mM": str
        Polarization for companion
    spec_type = "SWAN_noneq": str
       spec_type (SWAN_noneq or LUT)
    fetch = 100e3: float
        fetch distance in m
    noise = True: bool
        Computation of noise
    k_l = None: float
        Separating wave number for merging the long and short wave spectra.
    swell = False: bool
        Set if Swell should be computed
    progress_bar = True: bool
        Activate or deactivate progress bar
    Returns:
    -------
    [dict, dict, dict, dict, array]
        Cospectra, Cross-spectra, imacs, cut-off, incidence
    """
    
    spec_samp   = getattr(par,'spec_samp')
    lambda_max  = getattr(par,'SAR_spectra_lambda_max')
    n           = getattr(par,'SAR_spectra_looks')
    pol         = getattr(par,'txpol')
    rxpol       = getattr(par,'rxpolbase')
    swell       = getattr(par,'swell')
    spec_type   = getattr(par,'spec_type_imacs_cutoff')
    spec_model  = getattr(par,'spec_model')
    k_l         = getattr(par,'k_l')
    noise       = getattr(par,'SAR_spectra_noise')

    # Fetch is set in LUT generation
    if fetch is None:
        fetch   = getattr(par,'fetch')
    
    # FIXME: add to param file
    short_wave_spec_type = 'polar'

    model_shp = model["wnd_norm"].shape
    
    # we will take low-pass filtered input grids to compute the spectra
    # FIXME: we assume that for real scenes spec_samp is never 1, but for the LUT it is. You do not want any filtering applied for the LUT.
    if spec_samp[0] != 1: # this lives under the assumption that both directions it is not 1
        # FIXME: if spec_samp is even, we have 1 row/column overlap between successive spectra
        L0 = spec_samp[0]
        L1 = spec_samp[1]
        if np.mod(spec_samp[0],2) == 0:
            L0=L0+1
        if np.mod(spec_samp[1],2) == 0:
            L1=L1+1
        fi = np.ones((L0, L1)) / L0 / L1
        w_x = np.cos(model["wnd_dir"]) * model["wnd_norm"]
        w_y = np.sin(model["wnd_dir"]) * model["wnd_norm"]
        w_x = conv2(w_x, fi, 'same')
        w_y = conv2(w_y, fi, 'same')

        # filter wind
        model["wnd_norm"] = np.sqrt(w_x ** 2 + w_y ** 2)
        model["wnd_dir"] = np.arctan2(w_y, w_x)

        # filter current gradients
        model["dudy"]=conv2(model["dudy"], fi, 'same')
        model["dudx"]=conv2(model["dudx"], fi, 'same')
        model["dvdy"]=conv2(model["dvdy"], fi, 'same')
        model["dvdx"]=conv2(model["dvdx"], fi, 'same')

    # set modulation transfer functions to zero
    # effectively we ignore the effect of currents on the transfer functions
    #mod_transfer['ux'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['uy'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['vx'] = np.zeros(mod_transfer['ux'].shape)
    #mod_transfer['vy'] = np.zeros(mod_transfer['ux'].shape)

    # Polarimetry for rotations
    rxpol, polbase = obs_tools.set_polarization(rxpol)
    
    # compute one SAR spectrum per [spec_samp] km x [spec_samp] km
    wn_grid = wave_number_grids_sar(lambda_max)
    kshp = wn_grid["k"].shape
    
    # az and grg grid for averaged spectra
    az      = model['az']
    grg     = model['grg']
    daz     = az[1]-az[0]
    dgrg    = grg[1]-grg[0]
    # az_ds   = np.arange(sizeaz[0], sizeaz[1], spec_samp[0]*daz) + spec_samp[0]*daz/2
    # grg_ds  = np.arange(sizer[0], sizer[1], spec_samp[1]*dgrg) + spec_samp[1]*dgrg/2
    az_ds   = az[::spec_samp[0]] + spec_samp[0]*daz/2
    grg_ds  = grg[::spec_samp[1]] + spec_samp[1]*dgrg/2
    mshp    = (az_ds.shape[0], grg_ds.shape[0])
    
    incidence = np.stack((
        obs_geo_trio.concordia.inc_m[0][::int(spec_samp[1])],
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
    u = np.sin(obs_geo_trio.concordia.inc_m) + np.cos(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b)
    me_ang_ha = np.arctan2(np.sin(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b), u)
    u = np.sin(obs_geo_trio.discordia.inc_m) + np.cos(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b)
    me_ang_hb = np.arctan2(np.sin(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b), u)
    me_ang = np.stack((
        np.zeros_like(me_ang_ha), 
        me_ang_ha,
        me_ang_hb), axis=-1).squeeze()
    me_ang = me_ang[::int(spec_samp[1]),:]
    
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

    # co-spectra and cross=spectra
    listsat = ("S1", "HA", "HB")
    co_spec = {}
    cr_spec = {}
    macs = {}
    cutoff = {}
    swh = {}

    for key in listsat:
        co_spec[key] = {}
        cr_spec[key] = {}
        macs[key] = {}
        cutoff[key] = {}

    # some dictionaries for the output of spectra and derived parameters
    # shp = kx.shape
    SHPshp = (mshp[0], mshp[1], kshp[0], kshp[1])
    
    swh = np.zeros(mshp)
    lon = np.zeros(mshp)
    lat = np.zeros(mshp)
    
    print(f"Memory usage line 759 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")
    
    spec_out = xr.Dataset(
        data_vars={
            'cospec_r': (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]))),
            'cospec_i': (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]))),
            'crspec_r': (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]))),
            'crspec_i': (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0]))),
            'rmacs': (('az','grg','sat','pol'), np.zeros((mshp[0],mshp[1],3,2))),
            'imacs': (('az','grg','sat','pol'), np.zeros((mshp[0],mshp[1],3,2))),
            'cutoff': (('az','grg','sat','pol'), np.zeros((mshp[0],mshp[1],3,2))),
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
        spec_out['cospec_std']  = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))
        spec_out['crspec_std']  = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))
    
    if getattr(par,'save_noise_free_icsm',False):
        spec_out['cospec_r_nf'] = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))
        spec_out['cospec_i_nf'] = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))
        spec_out['crspec_r_nf'] = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))
        spec_out['crspec_i_nf'] = (('az','grg','sat','pol','kx','ky'), np.zeros((mshp[0],mshp[1],3,2,kx.shape[0],ky.shape[0])))

    for key in listsat:
        if key == "S1":
            # Here for now I chose to use H/V for S1, but we could also just stay with I (=H) and O (=V)
            co_spec[key] = {
                "H": np.zeros(SHPshp), 
                "V": np.zeros(SHPshp)}
            
            cr_spec[key] = {
                "H": np.zeros(SHPshp, dtype='complex'),
                "V": np.zeros(SHPshp, dtype='complex')}
            
            macs[key] = {
                "H": np.zeros(mshp, dtype='complex'),
                "V": np.zeros(mshp, dtype='complex')}
            
            cutoff[key] = {
                "H": np.zeros(mshp), 
                "V": np.zeros(mshp)}
            
        else:
            co_spec[key] = {
                polbase[0]: np.zeros(SHPshp),
                polbase[1]: np.zeros(SHPshp)}
        
            cr_spec[key] = {
                polbase[0]: np.zeros(SHPshp, dtype='complex'),
                polbase[1]: np.zeros(SHPshp, dtype='complex')}
        
            macs[key] = {
                polbase[0]: np.zeros(mshp, dtype='complex'),
                polbase[1]: np.zeros(mshp, dtype='complex')}
        
            cutoff[key] = {
                polbase[0]: np.zeros(mshp),
                polbase[1]: np.zeros(mshp)}

    tools.print_info_spec(spec_type)
    
    if spec_type == "WW3":
        ws = ws.assign_coords({"dir": (270 - ws.dir) % 360})
        ws = ws.sortby("dir")
    
    print(f"Memory usage line 840 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")
    
    # look in two directions through the scene
    for j in tools.progress(0, model_shp[1], step=spec_samp[1], progress_bar=pg): # this goes through the 'x-direction' (range)

        # observation geometry
        obs_geo_c_angles_j = obs_geo_trio.concordia.get_angles_at_index([0, j]) 
        obs_geo_d_angles_j = obs_geo_trio.discordia.get_angles_at_index([0, j])
        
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

            #print('Az spectrum ' + str(i+1) + ' of ' + str(model_shp[0]))

            # This computes a local wind-wave spectrum for SAR transfer function
            # The wind-wave spectrum S_ku is computed on a logaritmic wave number grid
            B, S_ku = compute_spec(
                ws, 
                wn, 
                model, 
                model_shp, 
                spec_type, 
                spec_model,
                mod_transfer, 
                (i, j), 
                fetch=fetch, 
                swell=swell, 
                short_wave_spec_type=short_wave_spec_type, 
                k_l=k_l)
            
            rwnd_dir = model["wnd_dir"][i, j]
            nwnd_local = model["wnd_norm"][i, j]

            # This computes the 'resolved' wave spectrum on a Cartesian grid
            # To this wave spectrum the SAR spectral transfer functions will be applied
            if (spec_type == "SWAN_noneq" or spec_type == "Elf_noneq") and spec_model != "WW3":
                ws_dir = 90 - (ws.dir - 180)
                # # on this grid the SAR spectrum is computed
                # get long-wave spectrum as the average of
                spec_count = 0
                E = np.zeros(ws.efth[0, j + i * model_shp[1], :, :].shape)
                # These loops add up the spectra over the region designated by spec_samp and averages them
                # This can probably be done more efficiently
                # FIXME: we make the odd/even spec_samp to odd filter length (so creates overlap)
                for jj in range(j - int(spec_samp[1] / 2), j + int(spec_samp[1] / 2) + 1):
                    for ii in range(i - int(spec_samp[0] / 2), i + int(spec_samp[0] / 2) + 1):
                        if np.logical_and(jj > -1, jj < model_shp[1]):
                            if np.logical_and(ii > -1, ii < model_shp[0]):
                                E_temp = ws.efth[0, j + i * model_shp[1], :, :]
                                E_temp = np.array(E_temp.values)
                                E = E + E_temp
                                spec_count = spec_count + 1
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
                # ws_dir = 90 - (ws.dir - 180)
                ws_dir = ws.dir # This rotation has been done outside the loops
                
                E = np.zeros((ws.freq.values.shape[0],ws.dir.values.shape[0]))
                # These loops add up the spectra over the region designated by spec_samp and averages them
                # This can probably be done more efficiently
                # FIXME: we make the odd/even spec_samp to odd filter length (so creates overlap)
                for jj in range(j - int(spec_samp[1] / 2), j + int(spec_samp[1] / 2) + 1):
                    for ii in range(i - int(spec_samp[0] / 2), i + int(spec_samp[0] / 2) + 1):
                        if np.logical_and(jj > -1, jj < model_shp[1]):
                            if np.logical_and(ii > -1, ii < model_shp[0]):
                                if 'lat' in ws.dims:
                                    E_temp = ws.efth.sel(lat=model['lat'][i,j], lon=model['lon'][i,j], method='nearest').values
                                elif 'lat' in ws.coords:
                                    E_temp = ws.efth.isel(station=((ws.lat - model['lat'][i,j])**2 + (ws.lon - model['lon'][i,j])**2).argmin().item()).values
                                else:
                                    raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
                                E = E + E_temp
                                spec_count = spec_count + 1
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
            else:
                dphi    = np.angle(np.exp(1j * (wn_grid["phi"] - rwnd_dir)))
                k       = wn_grid["k"]
                elf     = (swave_spectra.DandP_spread(k, dphi, nwnd_local, fetch) * swave_spectra.elfouhaily(k, nwnd_local, fetch) / k)
                S       = np.where(k > 0, elf, 0)


            # scaling to work with Fourier transforms
            # S = S * dks * dks * numberofk * numberofk
            S = S * wn_grid["dks"] * kshp[0] * kshp[1]
            # dks is already the two-dimensional cell size

            ii = int(i / spec_samp[0])
            jj = int(j / spec_samp[1])
            incidence[jj] = inc_tx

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
                k_r=k_r,
                cross=True,
                noise=noise,
                nord=4,
                pol=pol,
                polbase=rxpol,
                fetch=fetch,
                short_wave_spec_type='polar')
            
            print(f"Memory usage line 988 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")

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
                    spec_out['cutoff'] = spec_out['cutoff'].where(spec_out['rmacs'].notnull())
                    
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
                lon[ii, jj] = model['longitude'][i, j]
            if 'latitude' in model.keys():
                lat[ii, jj] = model['latitude'][i, j]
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
    
    print(f"Memory usage line 1102 spectrum_tools: {process.memory_info().rss / 1024**2:.2f} MB")
    
    return spec_out

def spectrum_short_waves_local(
    wnd_norm: float,
    phi_w: float,
    lambda_min: float,
    lambda_max: float,
    n_k: int,
    fetch: Optional[float] = 100e3,
    short_wave_spec_type: Optional[str] = 'polar',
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
    
    if short_wave_spec_type == 'polar':
        wave_number = wave_number_grids_polar(lambda_min, lambda_max, n_k)
    else:
        wave_number = wave_number_grids(lambda_min, lambda_max, n_k)

    wave_number["phi_w"] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    
    if short_wave_spec_type == 'polar':
        Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec_polar(
            wave_number["k"], wave_number["phi"], wnd_norm, fetch, phi_w
        )
    else:
        Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec(
            wave_number["k_x"], wave_number["k_y"], wnd_norm, fetch, phi_w, wave_number["dks"]
        )
    Sm = np.where(wave_number["k"] > 0, Bm * wave_number["k"] ** -4, 0)
    
    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    if short_wave_spec_type == 'polar':
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
            Sm, wave_number["k"], wave_number["phi"], wnd_norm, fetch, m_star=0.9
        )
        # FIXME: wind transfer function set to zero (not used anyway)
        Tw=0
    else:
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
            Sm, wave_number["k_x"], wave_number["k_y"], wnd_norm, fetch, m_star=0.9
        )
        # This wind modulation transfer function should be applied to the
        # curvature spectrum 'Bm'
        Tw = hr_var.Johannessen2005_wind(
            wave_number["k_x"], wave_number["k_y"], wnd_norm, phi_w, m_star=0.9
        )

    mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}
    return mod_transfer, wave_number

def spectrum_short_waves(
    model: dict,
    lambda_min: float,
    lambda_max: float,
    n_k: int,
    fetch: float = 100e3,
    short_wave_spec_type: str = 'polar',
):
    """Get reference spectrum from SWAN or other implemented model
    Parameters:
    -----------
    model: dict
        model dictionary ('wnd_v', 'wnd_u', 'wnd_norm', 'wnd_dir')
    lambda_min: float
        minimal wavelength value
    lambda_max: float
        maximal wavelength value
    n_k: int
        Number of wavelength for the spectrum
    fetch: float
        Length of fetch in m


    """
    # neq_spec = 'SWAN'

    # mean wind direction
    # scene size cannot be too big
    if short_wave_spec_type == 'polar':
        wave_number = wave_number_grids_polar(lambda_min, lambda_max, n_k)
    else:
        wave_number = wave_number_grids(lambda_min, lambda_max, n_k)
    phi_w = np.arctan2(np.mean(model["wnd_v"]), np.mean(model["wnd_u"]))

    wave_number["phi_w"] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    U_mean = np.nanmean(model["wnd_norm"])
    if short_wave_spec_type == 'polar':
        Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec_polar(
            wave_number["k"], wave_number["phi"], U_mean, fetch, phi_w
        )
    else:
        Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec(
            wave_number["k_x"], wave_number["k_y"], U_mean, fetch, phi_w, wave_number["dks"]
        )
    Sm = np.where(wave_number["k"] > 0, Bm * wave_number["k"] ** -4, 0)
    # Nm = np.where(wave_number['k'] > 0,
    #                  wave_number['omega'] / wave_number['k'] * Bm, 0)

    # significant wave height (just for checking)
    #Hs = 4 * np.sqrt(np.sum(Sm * wave_number['dks']))

    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    if short_wave_spec_type == 'polar':
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2014_currents(
            Sm, wave_number["k"], wave_number["phi"], U_mean, fetch, m_star=0.9
        )
        # FIXME: wind transfer function set to zero (not used anyway)
        Tw=0
    else:
        Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
            Sm, wave_number["k_x"], wave_number["k_y"], U_mean, fetch, m_star=0.9
        )
        # This wind modulation transfer function should be applied to the
        # curvature spectrum 'Bm'
        Tw = hr_var.Johannessen2005_wind(
            wave_number["k_x"], wave_number["k_y"], U_mean, phi_w, m_star=0.9
        )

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
    ef = trapezoid(freq[np.newaxis,:] * E, theta, axis=0)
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