import logging
from collections import namedtuple
from typing import Tuple

import numpy as np
from scipy.integrate import trapezoid
import xarray as xr

from drama.performance.sar.azimuth_performance import mode_from_conf
from drama.io import cfg as cfg
from drama.performance.sar import SARModeFromCfg, AASRdata
from drama.geo.bistatic_pol import CompanionPolarizations

import stereoid.oceans.waves.wave_spectra as wave_spectra
from stereoid.oceans.forward_models.RIM_constants import constants as co
import stereoid.oceans.forward_models.spectrum_tools as spec_tools
import stereoid.oceans.forward_models.wrappers as wrappers
import stereoid.oceans.tools.observation_tools as obs_tools
import stereoid.utils.tools as tools
from stereoid.instrument import ObsGeoAngles, RadarModel
from stereoid.polarimetry import pol_rotations as polrot
import stereoid.instrument.tops_model as TOPS
import stereoid.oceans.visualization.wave_spectra_plot as wsplt


# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])


def rotation_companion(obs_geo, inc_tx: float, ws: dict
                       ) -> Tuple[float, np.ndarray, np.ndarray]:
    """ Compute rotation vector for Companion
    Parameters:
    -----------
    obs_geo: Obsgeo
        Geometry object
    inc_tx: float
        incidence angle
    ws: dict
        Wavelength dictionary
    Return:
    ------
    float, array, array
    bistatic angle, vtx, wts
    """
    bist_ang = obs_geo.swth_geo.inc2bistatic_angle_az(inc_tx, ascending=obs_geo.ascending)
    inc_rx = obs_geo.swth_geo.inc2slave_inc(inc_tx, ascending=obs_geo.ascending)
    bistatic_angle_me=np.arctan2(np.sin(bist_ang) * np.sin(inc_rx),
                             (np.sin(inc_tx) + np.cos(bist_ang) * np.sin(inc_rx)))

    xy, uv = obs_tools.compute_rotation(bistatic_angle_me, ws)
    vtx, wts = wrappers.interp_weights(xy, uv)
    # kr_c = k0 * obs_geo_concordia.swth_geo.inc2me_k_scaling(inc_tx)
    return bistatic_angle_me, vtx, wts


def backscatter_doppler(
    ws,
    model,
    obs_geo_trio,
    wn,
    fetch,
    par,
):
    """Simulate polarimetric bistatic backscatter, covariance, and Doppler.

    Parameters
    ----------
    ws : xarray.Dataset or None
        Long-wave spectrum dataset.
    model : dict
        Prepared wind, current, location, and gradient scene fields.
    obs_geo_trio : ObsGeoTrio
        Sentinel-1 and companion observation geometries.
    wn : dict
        Wavenumber grid used to evaluate each local spectrum.
    fetch : float or None
        Fetch override for LUT runs; regular runs estimate fetch from the
        input wave spectrum.
    par : drama.io.cfg.ConfigFile
        Forward-model settings, including polarizations, spectral choices and
        the orbit direction (``ascending``, default True).

    Returns
    -------
    xarray.Dataset
        Noise-free L1b variables and coordinates, including NRCS, covariance,
        Doppler, wave-breaking fraction, and estimated fetch and wave height.

    The function evaluates a local wave spectrum at each valid scene pixel,
    applies monostatic and bistatic scattering models, and assembles L1b data.
    The cross-pol NRCS and Doppler contain wave breaking and Bragg scattering.
    ``xdop`` is the phase of the cross-channel term relative to the channel
    covariance, so a negative covariance does not add pi. ``dop`` and ``xdop``
    include the current Doppler; ``wave_dop`` and ``wave_xdop`` do not.
    """
    # TODO: The wrappers should go to the forward_models directory, as they are part of the RIM
    
    f0                      = getattr(par,'f0')
    txpol                   = getattr(par,'txpol')
    rxpol                   = getattr(par,'rxpolbase')
    spec_type               = getattr(par,'spec_type_doppler_backscatter')
    spec_model              = getattr(par,'spec_model')
    k_l                     = getattr(par,'k_l')
    add_current_Doppler     = getattr(par,'add_current_Doppler')
    progress_bar            = getattr(par,'progress_bar')
    ascending               = getattr(par,'ascending',True)

    # polarimetry for rotations
    # pol='V'
    SHP = model["wnd_norm"].shape
    rxpol, polbase = obs_tools.set_polarization(rxpol)
    # monostatic
    nrcs_mono, dop_mono, q = wrappers.make_grids_mono(SHP)

    # bistatic (heading)
    nrcs_me1, dop_me1, _ = wrappers.make_grids_bistatic(SHP)
    
    # bistatic (trailing)
    nrcs_me2, dop_me2, _ = wrappers.make_grids_bistatic(SHP)
    
    # Products as specified in Product Specification Document.
    nrcsd = {"S1": {}, "HA": {}, "HB": {}}
    dopd  = {"S1": {}, "HA": {}, "HB": {}}
    geom  = {"S1": {}, "HA": {}, "HB": {}}
    covd  = {
        "S1": np.zeros(SHP, dtype=complex),     # S1 has no M-m covariance
        "HA": np.full(SHP, np.nan + 1j*np.nan, dtype=complex),
        "HB": np.full(SHP, np.nan + 1j*np.nan, dtype=complex),
    }
    xdop = {
        "S1": np.zeros(SHP),                    # S1 has no cross-pol Doppler
        "HA": np.full(SHP, np.nan),
        "HB": np.full(SHP, np.nan),
    }
    
    for key in nrcsd.keys():
        geom[key] = {"incidence": np.zeros((SHP[0])), "other": np.zeros((SHP[0]))}
        if key == "S1":
            # Here for now I chose to use H/V for S1, but we could also just stay with m (=H) and M (=V)
            nrcsd[key] = {"H": np.full(SHP, np.nan), "V": np.full(SHP, np.nan)}
            dopd[key]  = {"H": np.full(SHP, np.nan), "V": np.full(SHP, np.nan)}
        else:
            nrcsd[key] = {polbase[0]: np.full(SHP, np.nan), polbase[1]: np.full(SHP, np.nan)}
            dopd[key]  = {polbase[0]: np.full(SHP, np.nan), polbase[1]: np.full(SHP, np.nan)}
        

    tools.print_info_spec(spec_type)
    (obs_geo_concordia, obs_geo_discordia) = (obs_geo_trio.concordia,obs_geo_trio.discordia)
    Hs = np.full(SHP, np.nan)
    
    # Peak wavenumber. Will be determined by compute_spec based on input wave spectrum
    # In LUT mode, k_p is determined by the input fetch
    k_p = np.full(SHP, np.nan)
    
    if spec_model != 'LUT':
        fetch   = np.full(SHP, np.nan)
    else:
        fetch   = np.ones(SHP) * fetch
    
    # loop over all pixels
    # goes over each column (constant range)
    k0 = np.pi * 2 * f0 / co.c

    # station-based WW3 spectra: build the KD-tree interpolator once
    if spec_model == 'WW3' and 'lat' not in ws.dims and 'lat' in ws.coords:
        interp = spec_tools.SpectralInterpolator(ws, k=3)

    for j in tools.progress(0, SHP[1], step=1, progress_bar=progress_bar):
        
        # Detect which pixels are valid in this column
        valid_i = np.flatnonzero(np.isfinite(model["wnd_norm"][:, j]))

        if valid_i.size == 0:
            continue

        # we use the griddata interpolator to rotate the spectrum
        # in azimuth this is always more-or-less the same, so we can use the same indices

        # read transmitter and receivers incident and bistatic angles
        (obs_geo_c_angles_j,obs_geo_d_angles_j) = (obs_geo_trio.concordia.get_angles_at_index([0, j]), 
                                                   obs_geo_trio.discordia.get_angles_at_index([0, j]))

        # for both the trailing and heading satellite we compute the monostatic equivalent geometry
        # this is required for the correct computation of backscatter and Doppler (which includes a rotation of the spectrum)
        # relevant variables are:
        # - 'bistatic_angle_me_c/d': wrongly named, it is the angle between the ground-range direction and 'cross-track'
        # - 'inc_me_c/d': monostatic equivalent incidence angle
        # - 'kr_c/d': the effective range-projected wavelength (will not change too much)
        inc_tx = obs_geo_c_angles_j.inc_m
        
        # HA/Concordia (leading): monstatic equivalent angles and wavenumbers
        inc_me_c            = obs_geo_concordia.swth_geo.inc2me_inc(inc_tx, ascending=obs_geo_concordia.ascending)
        inc_rx              = obs_geo_c_angles_j.inc_b
        bist_ang            = obs_geo_c_angles_j.bist_ang
        bistatic_angle_me_c = np.arctan2(np.sin(bist_ang) * np.sin(inc_rx), (np.sin(inc_tx) + np.cos(bist_ang) * np.sin(inc_rx)))
        obs_geo_me_angles_c = ObsGeoAngles(inc_me_c, None, bistatic_angle_me_c)
        kr_c                = k0 * obs_geo_concordia.swth_geo.inc2me_k_scaling(inc_tx, ascending=obs_geo_concordia.ascending)
        
        # HB/Discordia (trailing): monstatic equivalent angles and wavenumbers
        inc_me_d            = obs_geo_discordia.swth_geo.inc2me_inc(inc_tx, ascending=obs_geo_discordia.ascending)
        inc_rx              = obs_geo_d_angles_j.inc_b
        bist_ang            = obs_geo_d_angles_j.bist_ang
        bistatic_angle_me_d = np.arctan2(np.sin(bist_ang) * np.sin(inc_rx), (np.sin(inc_tx) + np.cos(bist_ang) * np.sin(inc_rx)))
        obs_geo_me_angles_d = ObsGeoAngles(inc_me_d, None, bistatic_angle_me_d)
        kr_d                = k0 * obs_geo_discordia.swth_geo.inc2me_k_scaling(inc_tx, ascending=obs_geo_discordia.ascending)

        for i in valid_i:  # goes over each valid pixel (y-direction)

            # Local wind
            wnd_dir     = model["wnd_dir"][i, j]
            nwnd_local  = model["wnd_norm"][i, j]

            # Read local wave spectrum
            if spec_model == 'WW3':
                if 'lat' in ws.dims:
                    E = ws.efth.sel(lat=model['lat'][i,j], lon=model['lon'][i,j], method='nearest').values
                elif 'lat' in ws.coords:
                    E = interp(model['lat'][i, j].item(),model['lon'][i, j].item())
                else:
                    raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
                
                # this tells you what is getting indexed (for debugging)
                # lat_vals = ws.lat.values
                # lon_vals = ws.lon.values
                # lat_idx = np.argmin(np.abs(lat_vals -  model['lat'][i, j]))
                # lon_idx = np.argmin(np.abs(lon_vals -  model['lon'][i, j]))
            
            elif spec_model == 'LUT':
                E = None    
            else: 
                E =  ws.efth[0, j + i * SHP[1], :, :].values

            if 'wave_breaking' in model.keys():
                q_model = model['wave_breaking'][i,j]

            # computes a wind-wave spectrum (or what we refer to as short waves) for each pixel on a non-linear wavenumber grid
            B, S, S_q, k_p[i,j] = spec_tools.compute_spec(
                ws,
                wn,
                model,
                SHP,
                spec_type,
                spec_model,
                (i, j), 
                fetch=fetch[i,j], 
                k_l=k_l
            )

            # Estimate the fetch and SWH to check if the magnitudes make sense
            # This fetch is not used for anything, it's just an approximate guess
            if spec_type != 'LUT':
                fetch[i, j] = wave_spectra.fetch_from_kp(k_p[i,j],nwnd_local)
                Ef          = trapezoid(E, ws.dir.values, axis=1)
                m0          = trapezoid(Ef, ws.freq.values)
                Hs[i,j]     = 4 * np.sqrt(m0) 

            # Plot the wave, curvature, etc specta in wavenumber domain (for debugging)
            # wsplt.plot_wavenumber_spectra(S, wn['k'], wn['phi'])

            # - monostatic - #
            # the monostatic wrapper computes monostatic backscatter, Doppler and the wave breaking fraction
            # backscatter and Doppler are subdivided in specular, breaking, Bragg and 'cross' contributions
            # the sum of all contributions is taken later
            # we input two times the local wind, which is a bit of a legacy issue, but leave it in for now, it will give use some flexibility

            # call the monostatic wrapper
            bkscatt = wrappers.backscatter_Doppler_mono_polar
            ij_smono, ij_dmono, qij = bkscatt(
                S,
                wn["k"],
                wn["phi"],
                wnd_dir,
                obs_geo_c_angles_j,
                nwnd_local,
                k_p[i,j],
                k_r=k0,
                degrees=False,
                u10_local=nwnd_local,
                pol=txpol,
                S_q=S_q,
            )
            
            for key in nrcs_mono.keys():
                nrcs_mono[key][i, j] = ij_smono[key]
            for key in dop_mono.keys():
                dop_mono[key][i, j] = ij_dmono[key]
            q[i, j] = qij

            # test_nrcs = 10*np.log10(nrcs_mono["Bragg"][i,j]*(1 - qij) + nrcs_mono["wave_breaking"][i,j]*qij)
            # if qij > 0.1: #or test_nrcs > -10:
            #     print('hi')

            # for debugging
            # wsplt.plot_wave_breaking(S, wn['k'], wn['phi'], nwnd_local)
            # wsplt.plot_wavenumber_spectra(S, wn['k'], wn['phi'], u10=nwnd_local, k_p=k_p[i,j])
            # B, S = spec_tools.compute_spec(ws,wn,model,SHP,spec_type,mod_transfer, (i, j), fetch=fetch, k_l=k_l,short_wave_spec_type=short_wave_spec_type)
            # wsplt.plot_polar_spec(np.log10(S), wn['k'], wn['phi'], k_l=10*k_p, title='merged wave spectrum (wavenumber, trig)', vmin=-5, vmax=0, rad_lims=(0,10))
            # wsplt.plot_polar_efth(ws,lat=model['lat'][i, j],lon=model['lon'][i, j],figsize=(8,6), rad_lims=(0,0.9),style='nautical')
            # site=j + i * SHP[1]+1; wsplt.plot_polar_efth(ws,site=site,figsize=(8,6),style='nautical')
                

            # - bistatic leading (HA) - #
            # The bistatic scattering is computing by rotating the input spectrum into the ground-range direction
            # Note that the associated wind direction should also be rotated
            # Input into the wrapper requires the monostatic equivalent geometry and the projected/scaled radar wave number
            # Note also that inside the monostatic equivalent wrapper the multiplication with wave breaking fraction q is already done
            # rotate the spectrum
            # FIXME: why is this implemented differently than for S-1 (where q is applied, etc)
            
            wn["S"] = S
            Sb      = obs_tools.compute_rotation_polar(bistatic_angle_me_c, wn)
            bkscatt = wrappers.backscatter_Doppler_monoeq_polar
            ij_sbi, ij_dbi = bkscatt(
                Sb,
                wn["k"],
                wn["phi"],
                wnd_dir + bistatic_angle_me_c,
                obs_geo_me_angles_c,
                obs_geo_c_angles_j,
                nwnd_local,
                k_p[i,j],
                'V',
                degrees=False,
                k_r=kr_c,
                u10_local=nwnd_local,
                S_q=S_q,
            )

            for key in nrcs_me1.keys():
                nrcs_me1[key][i, j] = ij_sbi[key]
            for key in dop_me1.keys():
                dop_me1[key][i, j] = ij_dbi[key]

            # - bistatic trailing (HB) - #
            # Analog to the bistatic heading scatter and Doppler
            # rotate the spectrum
            Sb      = obs_tools.compute_rotation_polar(bistatic_angle_me_d, wn)
            bkscatt = wrappers.backscatter_Doppler_monoeq_polar
            ij_sbi, ij_dbi = bkscatt(
                Sb,
                wn["k"],
                wn["phi"],
                wnd_dir + bistatic_angle_me_d,
                obs_geo_me_angles_d,
                obs_geo_d_angles_j,
                nwnd_local,
                k_p[i,j],
                'V',
                degrees=False,
                k_r=kr_d,
                u10_local=nwnd_local,
                S_q=S_q,
            )
            

            for key in nrcs_me2.keys():
                nrcs_me2[key][i, j] = ij_sbi[key]
            for key in dop_me2.keys():
                dop_me2[key][i, j] = ij_dbi[key]

            # end for i
            
        # Polarimetry is handled by separating three contributions:
        # - regular (Bragg) scattering
        # - specular type scattering (specular and wave breaking)
        # - cross-pol
        # Here I have a fixed geometry, i.e. all point are at the same range
        # LIST_BI =['Bragg', 'specular', 'wave_breaking', 'Bragg_cross','specular_cross', 'wave_breaking_cross']
        
        # --- HA ---
        sigma_r     = nrcs_me1["Bragg"][:, j]
        sigma_s     = nrcs_me1["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]
        # Cross-pol: wave breaking and Bragg (Kudryavtsev et al. 2019), q already applied
        sigma_cp    = nrcs_me1["wave_breaking_cross"][:, j] + nrcs_me1["Bragg_cross"][:, j]
        cov_bi1     = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_concordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
            ascending=ascending,
        )
        # PLD: we compute a phasor with the amplitude set by the corresponding NRCS
        # and a small phase proportional to the Doppler velocity of the component
        # The factor 100 is arbitrary, but it should be fine
        
        # PLD (29/10/2025): Alternative way to compute the phase contributions
        # We compute the phases and pass them to monoeq2bistatic, which now take them as input
        # and applies them internally
        
        dphase_vv_r = dop_me1["Bragg_vv"][:, j] / 100
        dphase_hh_r = dop_me1["Bragg_hh"][:, j] / 100
        dphase_s    = (nrcs_me1["specular"][:, j] * dop_me1["specular"][:, j]  +  
                       nrcs_me1["wave_breaking"][:, j] * dop_me1["wave_breaking"][:, j]) / (nrcs_me1["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]) / 100
        dphase_cp   = (nrcs_me1["wave_breaking_cross"][:, j] * dop_me1["wave_breaking_cross"][:, j] +
                       nrcs_me1["Bragg_cross"][:, j] * dop_me1["Bragg_cross"][:, j]) / sigma_cp / 100


        xcov_bi1 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_concordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
            dphase_hh_r=dphase_hh_r,
            dphase_vv_r=dphase_vv_r,
            dphase_s=dphase_s,
            dphase_cp=dphase_cp,
            ascending=ascending,
        )

        # NRCS and Doppler come from the (scattering) covariance matrices
        # Note that ground-projected Doppler velocity has to be 'unlogged'
        # The Doppler velocity is then converted to Doppler frequency [Hz]
        nrcsd["HA"][polbase[0]][:, j]   = cov_bi1[:, 0, 0]
        nrcsd["HA"][polbase[1]][:, j]   = cov_bi1[:, 1, 1]
        dopd["HA"][polbase[0]][:, j]    = np.angle(xcov_bi1[:, 0, 0]) * (-100) * kr_c / np.pi * np.sin(inc_me_c)
        dopd["HA"][polbase[1]][:, j]    = np.angle(xcov_bi1[:, 1, 1]) * (-100) * kr_c / np.pi * np.sin(inc_me_c)
        # The cross term xcov[0,1] ~ cov[0,1] * exp(1j*phi) can have a negative cov[0,1]
        # (always for HB, whose M/m rotation has the opposite sign). Its angle is then
        # pi + phi, and pi would be read as Doppler. Taking the phase relative to cov[0,1]
        # leaves only phi.
        xdop["HA"][:, j]                = np.angle(xcov_bi1[:, 0, 1] * np.conj(cov_bi1[:, 0, 1])) * (-100) * kr_c / np.pi * np.sin(inc_me_c)
        covd["HA"][:, j]                = cov_bi1[:, 0, 1]

        # --- HB ---
        # Polarimetry for HB is equivalent to the first (but with different geometry)
        sigma_r     = nrcs_me2["Bragg"][:, j]
        sigma_s     = nrcs_me2["specular"][:, j] + nrcs_me2["wave_breaking"][:, j]
        sigma_cp    = nrcs_me2["wave_breaking_cross"][:, j] + nrcs_me2["Bragg_cross"][:, j]

        cov_bi2 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_discordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
            ascending=ascending,
        )
        
        dphase_vv_r = dop_me2["Bragg_vv"][:, j] / 100
        dphase_hh_r = dop_me2["Bragg_hh"][:, j] / 100
        dphase_s    = (nrcs_me2["specular"][:, j] * dop_me2["specular"][:, j]  +  
                       nrcs_me2["wave_breaking"][:, j] * dop_me2["wave_breaking"][:, j]) / (nrcs_me2["specular"][:, j] + nrcs_me2["wave_breaking"][:, j]) / 100
        dphase_cp   = (nrcs_me2["wave_breaking_cross"][:, j] * dop_me2["wave_breaking_cross"][:, j] +
                       nrcs_me2["Bragg_cross"][:, j] * dop_me2["Bragg_cross"][:, j]) / sigma_cp / 100
        
        xcov_bi2 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_discordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
            dphase_hh_r=dphase_hh_r,
            dphase_vv_r=dphase_vv_r,
            dphase_s=dphase_s,
            dphase_cp=dphase_cp,
            ascending=ascending,
        )

        # NRCS and Doppler come from the (scattering) covariance matrices
        nrcsd["HB"][polbase[0]][:, j]   = cov_bi2[:, 0, 0]
        nrcsd["HB"][polbase[1]][:, j]   = cov_bi2[:, 1, 1]
        dopd["HB"][polbase[0]][:, j]    = np.angle(xcov_bi2[:, 0, 0]) * (-100) * kr_d/ np.pi * np.sin(inc_me_d)
        dopd["HB"][polbase[1]][:, j]    = np.angle(xcov_bi2[:, 1, 1]) * (-100) * kr_d/ np.pi * np.sin(inc_me_d)
        # Phase relative to cov[0,1], which is negative for HB (see HA above)
        xdop["HB"][:, j]                = np.angle(xcov_bi2[:, 0, 1] * np.conj(cov_bi2[:, 0, 1])) * (-100) * kr_d/ np.pi * np.sin(inc_me_d)
        covd["HB"][:, j]                = cov_bi2[:, 0, 1]

        # end for j

    # Sentinel-1 NRCS and Doppler
    # Cross-pol: wave breaking and Bragg, with the Doppler weighted by their NRCS
    nrcs_cp_s1  = nrcs_mono["wave_breaking_cross"] * q + nrcs_mono["Bragg_cross"] * (1 - q)
    dop_cp_s1   = -(nrcs_mono["wave_breaking_cross"] * q * dop_mono["wave_breaking_cross"] +
                    nrcs_mono["Bragg_cross"] * (1 - q) * dop_mono["Bragg_cross"]) / nrcs_cp_s1 \
                  * k0 / np.pi * np.sin(obs_geo_concordia._inc_m)
    # Co-pol: specular, Bragg (of the transmit polarization) and wave breaking,
    # with the Doppler weighted by their NRCS
    dop_br_s1   = dop_mono["Bragg_vv"] if txpol.upper() == "V" else dop_mono["Bragg_hh"]
    nrcs_co_s1  = (nrcs_mono["Bragg"] + nrcs_mono["specular"]) * (1 - q) + nrcs_mono["wave_breaking"] * q
    dop_co_s1   = -(nrcs_mono["specular"] * (1 - q) * dop_mono["specular"] +
                    nrcs_mono["Bragg"] * (1 - q) * dop_br_s1 +
                    nrcs_mono["wave_breaking"] * q * dop_mono["wave_breaking"]) / nrcs_co_s1 \
                  * k0 / np.pi * np.sin(obs_geo_concordia._inc_m)
    if txpol == "V" or txpol == "v":
        nrcsd["S1"]["H"]    = nrcs_cp_s1
        nrcsd["S1"]["V"]    = nrcs_co_s1
        dopd["S1"]["H"]     = dop_cp_s1
        dopd["S1"]["V"]     = dop_co_s1

    else:
        print('Warning! For now only use V transmission!')
        nrcsd["S1"]["V"]    = nrcs_cp_s1
        nrcsd["S1"]["H"]    = nrcs_co_s1
        dopd["S1"]["V"]     = dop_cp_s1
        dopd["S1"]["H"]     = dop_co_s1
    
    # Define the output dataset
    incidence = np.stack((
        obs_geo_trio.sentinel1.inc_m[0], 
        obs_geo_trio.concordia.inc_b[0],
        obs_geo_trio.discordia.inc_b[0]), axis=-1)
    
    # This is the squint angle of the actual receiver
    bist_ang = np.stack((
        np.zeros_like(obs_geo_trio.concordia.bist_ang[0]), 
        obs_geo_trio.concordia.bist_ang[0],
        obs_geo_trio.discordia.bist_ang[0]), axis=-1)
    
    # This is the squint angle of the monstatic equivalent
    u = np.sin(obs_geo_trio.concordia.inc_m) + np.cos(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b)
    me_ang_ha = np.arctan2(np.sin(obs_geo_trio.concordia.bist_ang) * np.sin(obs_geo_trio.concordia.inc_b), u)
    u = np.sin(obs_geo_trio.discordia.inc_m) + np.cos(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b)
    me_ang_hb = np.arctan2(np.sin(obs_geo_trio.discordia.bist_ang) * np.sin(obs_geo_trio.discordia.inc_b), u)
    me_ang = np.stack((
        np.zeros_like(me_ang_ha), 
        me_ang_ha,
        me_ang_hb), axis=-1).squeeze()
    
    # Pol decomposition
    polgeo_a = CompanionPolarizations(getattr(par,'mission_config_file'), -getattr(par,'dau')/7.4e3)
    polgeo_b = CompanionPolarizations(getattr(par,'mission_config_file'), getattr(par,'dau')/7.4e3)
    
    # Rotation angles
    # FIXME: I assume these functions use the S1 inc angles as reference but this should be checked
    phi_p_a     = polgeo_a.inc2PTProt(incidence[:,0], ascending=ascending)
    phi_p_b     = polgeo_b.inc2PTProt(incidence[:,0], ascending=ascending)
    f_r_a       = ((polgeo_a.inc2Elfouhailiynorm(incidence[:,0], txpol='m', ascending=ascending)**2) / 
                   (polgeo_a.inc2Elfouhailiynorm(incidence[:,0], txpol='M', ascending=ascending)**2) )
    f_r_b       = ((polgeo_b.inc2Elfouhailiynorm(incidence[:,0], txpol='m', ascending=ascending)**2) / 
                   (polgeo_b.inc2Elfouhailiynorm(incidence[:,0], txpol='M', ascending=ascending)**2) )
    
    # Convert nrcs components back to major-minor pol basis
    # Note: these quantities are not actually used, they are for only for consistency checks
    # The wave_breaking_cross and Bragg_cross terms contribute to nrcs_Mm
    nrcs_bragg_VM_a = np.cos(phi_p_a)**2 * nrcs_me1["Bragg"]
    nrcs_bragg_VM_b = np.cos(phi_p_b)**2 * nrcs_me2["Bragg"]
    nrcs_bragg_Vm_a = np.sin(phi_p_a)**2 * nrcs_me1["Bragg"] * f_r_a
    nrcs_bragg_Vm_b = np.sin(phi_p_b)**2 * nrcs_me2["Bragg"] * f_r_b
    nrcs_wb_VM_a    = np.cos(phi_p_a)**2 * nrcs_me1["wave_breaking"]
    nrcs_wb_VM_b    = np.cos(phi_p_b)**2 * nrcs_me2["wave_breaking"]
    nrcs_wb_Vm_a    = np.sin(phi_p_a)**2 * nrcs_me1["wave_breaking"]
    nrcs_wb_Vm_b    = np.sin(phi_p_b)**2 * nrcs_me2["wave_breaking"]
    nrcs_wbc_Vm_a   = np.cos(phi_p_a)**2 * nrcs_me1["wave_breaking_cross"]
    nrcs_wbc_Vm_b   = np.cos(phi_p_b)**2 * nrcs_me2["wave_breaking_cross"]
    nrcs_brc_Vm_a   = np.cos(phi_p_a)**2 * nrcs_me1["Bragg_cross"]
    nrcs_brc_Vm_b   = np.cos(phi_p_b)**2 * nrcs_me2["Bragg_cross"]

    # Note, we use pol incides 'm' and 'M' in the dataset, with the understanding that 
    # 'm' = 'H' and 'M' = 'V' for S-1
    l1b_out = xr.Dataset(  
        data_vars={
            'nrcs': (('az','grg','sat','pol'), np.zeros((SHP[0], SHP[1], 3, 2))),
            'nrcs_bragg': (('az','grg','sat','pol'), np.zeros((SHP[0], SHP[1], 3, 2))),
            'nrcs_bragg_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_specular_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_wb': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'nrcs_wb_cross': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'nrcs_wb_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_wb_cross_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_bragg_cross': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'nrcs_bragg_cross_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'xdop': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'wave_dop': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'dop_vel_bragg_vv_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_vel_bragg_hh_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_vel_specular_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_vel_wb_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_vel_wb_cross_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_vel_bragg_cross_me': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'cov_r': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'cov_i': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'q': (('az','grg'), np.zeros((SHP[0],SHP[1]))),
            'fetch': (('az','grg'), np.zeros((SHP[0],SHP[1]))),
            'k_p': (('az','grg'), np.zeros((SHP[0],SHP[1]))),
            'Hs': (('az','grg'), np.zeros((SHP[0],SHP[1]))),
        },
        coords={
            "az": model['az'], 
            "grg": model['grg'], 
            "sat": ['S1','HA','HB'],
            "pol": ['m','M'],
            "latitude":(("az","grg"),model['lat']), 
            "longitude":(("az","grg"),model['lon']),
            "inc": (("grg","sat"), incidence),
            "bist_ang": (("grg","sat"), bist_ang), # this is called phi_s in the output
            "phi_s_me": (("grg","sat"), -me_ang),
            "phi_r": (("az","grg"), model['phi_r']),
        },
    )
    
    # Bistatic NRCS    
    l1b_out['nrcs'].loc[{'sat':'S1','pol':'M'}]             = nrcsd["S1"]["V"]                  # VV
    l1b_out['nrcs'].loc[{'sat':'S1','pol':'m'}]             = nrcsd["S1"]["H"]                  # VH
    l1b_out['nrcs'].loc[{'sat':'HA','pol':'M'}]             = nrcsd["HA"][polbase[1]]           # VM
    l1b_out['nrcs'].loc[{'sat':'HA','pol':'m'}]             = nrcsd["HA"][polbase[0]]           # Vm
    l1b_out['nrcs'].loc[{'sat':'HB','pol':'M'}]             = nrcsd["HB"][polbase[1]]           # VM
    l1b_out['nrcs'].loc[{'sat':'HB','pol':'m'}]             = nrcsd["HB"][polbase[0]]           # Vm
    
    # COV
    l1b_out['cov_r'].loc[{'sat':'S1'}]                      = np.real(covd["S1"])
    l1b_out['cov_i'].loc[{'sat':'S1'}]                      = np.imag(covd["S1"])
    l1b_out['cov_r'].loc[{'sat':'HA'}]                      = np.real(covd["HA"])
    l1b_out['cov_i'].loc[{'sat':'HA'}]                      = np.imag(covd["HA"])
    l1b_out['cov_r'].loc[{'sat':'HB'}]                      = np.real(covd["HB"])
    l1b_out['cov_i'].loc[{'sat':'HB'}]                      = np.imag(covd["HB"])
    
    # Bistatic NRCS components
    # Note: bistatic companion quantities already have 'q' applied
    # Quantities not specifically set here default to zero
    l1b_out['nrcs_bragg'].loc[{'sat':'S1','pol':'M'}]       = nrcs_mono["Bragg"]*(1-q)           # VV
    l1b_out['nrcs_bragg'].loc[{'sat':'HA','pol':'M'}]       = nrcs_bragg_VM_a                    # VV term in VM
    l1b_out['nrcs_bragg'].loc[{'sat':'HB','pol':'M'}]       = nrcs_bragg_VM_b                    # VV term in VM
    l1b_out['nrcs_bragg'].loc[{'sat':'S1','pol':'m'}]       = nrcs_mono["Bragg_cross"]*(1-q)     # VH 
    l1b_out['nrcs_bragg'].loc[{'sat':'HA','pol':'m'}]       = nrcs_bragg_Vm_a                    # VV term in Vm
    l1b_out['nrcs_bragg'].loc[{'sat':'HB','pol':'m'}]       = nrcs_bragg_Vm_b                    # VV term in Vm
    l1b_out['nrcs_bragg_cross'].loc[{'sat':'S1','pol':'m'}] = nrcs_mono["Bragg_cross"]*(1-q)     # VH (duplicate)
    l1b_out['nrcs_bragg_cross'].loc[{'sat':'HA','pol':'m'}] = nrcs_brc_Vm_a                      # VH term in Vm
    l1b_out['nrcs_bragg_cross'].loc[{'sat':'HB','pol':'m'}] = nrcs_brc_Vm_b                      # VH term in Vm
    l1b_out['nrcs_wb'].loc[{'sat':'S1','pol':'M'}]          = nrcs_mono["wave_breaking"]*q       # VV
    l1b_out['nrcs_wb'].loc[{'sat':'HA','pol':'M'}]          = nrcs_wb_VM_a                       # VV term in VM
    l1b_out['nrcs_wb'].loc[{'sat':'HB','pol':'M'}]          = nrcs_wb_VM_b                       # VV term in VM
    l1b_out['nrcs_wb'].loc[{'sat':'S1','pol':'m'}]          = nrcs_mono["wave_breaking_cross"]*q # VH
    l1b_out['nrcs_wb'].loc[{'sat':'HA','pol':'m'}]          = nrcs_wb_Vm_a                       # VV term in Vm
    l1b_out['nrcs_wb'].loc[{'sat':'HB','pol':'m'}]          = nrcs_wb_Vm_b                       # VV term in Vm
    l1b_out['nrcs_wb_cross'].loc[{'sat':'S1','pol':'m'}]    = nrcs_mono["wave_breaking_cross"]*q # VH (duplicate)
    l1b_out['nrcs_wb_cross'].loc[{'sat':'HA','pol':'m'}]    = nrcs_wbc_Vm_a                      # VH term in Vm
    l1b_out['nrcs_wb_cross'].loc[{'sat':'HB','pol':'m'}]    = nrcs_wbc_Vm_b                      # VH term in Vm
    
    
    # NRCS monstatic equivalents & components (S1 term is redundant)
    l1b_out['nrcs_bragg_me'].loc[{'sat':'S1'}]              = nrcs_mono["Bragg"]*(1-q)           # VV
    l1b_out['nrcs_bragg_me'].loc[{'sat':'HA'}]              = nrcs_me1["Bragg"]                  # VV
    l1b_out['nrcs_bragg_me'].loc[{'sat':'HB'}]              = nrcs_me2["Bragg"]                  # VV
    l1b_out['nrcs_specular_me'].loc[{'sat':'S1'}]           = nrcs_mono["specular"]*(1-q)        # VV
    l1b_out['nrcs_specular_me'].loc[{'sat':'HA'}]           = nrcs_me1["specular"]               # VV
    l1b_out['nrcs_specular_me'].loc[{'sat':'HB'}]           = nrcs_me2["specular"]               # VV
    l1b_out['nrcs_wb_me'].loc[{'sat':'S1'}]                 = nrcs_mono["wave_breaking"]*q       # VV
    l1b_out['nrcs_wb_me'].loc[{'sat':'HA'}]                 = nrcs_me1["wave_breaking"]          # VV
    l1b_out['nrcs_wb_me'].loc[{'sat':'HB'}]                 = nrcs_me2["wave_breaking"]          # VV
    l1b_out['nrcs_wb_cross_me'].loc[{'sat':'S1'}]           = nrcs_mono["wave_breaking_cross"]*q # VH
    l1b_out['nrcs_wb_cross_me'].loc[{'sat':'HA'}]           = nrcs_me1["wave_breaking_cross"]    # VH
    l1b_out['nrcs_wb_cross_me'].loc[{'sat':'HB'}]           = nrcs_me2["wave_breaking_cross"]    # VH
    l1b_out['nrcs_bragg_cross_me'].loc[{'sat':'S1'}]        = nrcs_mono["Bragg_cross"]*(1-q)     # VH
    l1b_out['nrcs_bragg_cross_me'].loc[{'sat':'HA'}]        = nrcs_me1["Bragg_cross"]            # VH
    l1b_out['nrcs_bragg_cross_me'].loc[{'sat':'HB'}]        = nrcs_me2["Bragg_cross"]            # VH
    
    # Bistatic Doppler (GDC)   
    l1b_out['dop'].loc[{'sat':'S1','pol':'M'}]          = dopd["S1"]["V"]                        # VV
    l1b_out['dop'].loc[{'sat':'S1','pol':'m'}]          = dopd["S1"]["H"]                        # VH
    l1b_out['dop'].loc[{'sat':'HA','pol':'M'}]          = dopd["HA"][polbase[1]]                 # VM
    l1b_out['dop'].loc[{'sat':'HA','pol':'m'}]          = dopd["HA"][polbase[0]]                 # Vm
    l1b_out['dop'].loc[{'sat':'HB','pol':'M'}]          = dopd["HB"][polbase[1]]                 # VM
    l1b_out['dop'].loc[{'sat':'HB','pol':'m'}]          = dopd["HB"][polbase[0]]                 # Vm
    
    # Cross-pol GDC (xGDC)
    l1b_out['xdop'].loc[{'sat':'S1'}]                   = xdop["S1"]
    l1b_out['xdop'].loc[{'sat':'HA'}]                   = xdop["HA"]
    l1b_out['xdop'].loc[{'sat':'HB'}]                   = xdop["HB"]
    
    # Doppler monostatic equivalents/components
    # These are the velocities of each scattering term on its own (not NRCS weighted)
    l1b_out['dop_vel_bragg_vv_me'].loc[{'sat':'S1'}]    = dop_mono["Bragg_vv"]                   # VV
    l1b_out['dop_vel_bragg_vv_me'].loc[{'sat':'HA'}]    = dop_me1["Bragg_vv"]                    # VV
    l1b_out['dop_vel_bragg_vv_me'].loc[{'sat':'HB'}]    = dop_me2["Bragg_vv"]                    # VV
    l1b_out['dop_vel_bragg_hh_me'].loc[{'sat':'S1'}]    = dop_mono["Bragg_hh"]                   # HH
    l1b_out['dop_vel_bragg_hh_me'].loc[{'sat':'HA'}]    = dop_me1["Bragg_hh"]                    # HH
    l1b_out['dop_vel_bragg_hh_me'].loc[{'sat':'HB'}]    = dop_me2["Bragg_hh"]                    # HH
    l1b_out['dop_vel_specular_me'].loc[{'sat':'S1'}]    = dop_mono["specular"]                   # VV
    l1b_out['dop_vel_specular_me'].loc[{'sat':'HA'}]    = dop_me1["specular"]                    # VV
    l1b_out['dop_vel_specular_me'].loc[{'sat':'HB'}]    = dop_me2["specular"]                    # VV
    l1b_out['dop_vel_wb_me'].loc[{'sat':'S1'}]          = dop_mono["wave_breaking"]              # VV
    l1b_out['dop_vel_wb_me'].loc[{'sat':'HA'}]          = dop_me1["wave_breaking"]               # VV
    l1b_out['dop_vel_wb_me'].loc[{'sat':'HB'}]          = dop_me2["wave_breaking"]               # VV
    l1b_out['dop_vel_wb_cross_me'].loc[{'sat':'S1'}]    = dop_mono["wave_breaking_cross"]        # VH
    l1b_out['dop_vel_wb_cross_me'].loc[{'sat':'HA'}]    = dop_me1["wave_breaking_cross"]         # VH
    l1b_out['dop_vel_wb_cross_me'].loc[{'sat':'HB'}]    = dop_me2["wave_breaking_cross"]         # VH
    l1b_out['dop_vel_bragg_cross_me'].loc[{'sat':'S1'}] = dop_mono["Bragg_cross"]                # VH
    l1b_out['dop_vel_bragg_cross_me'].loc[{'sat':'HA'}] = dop_me1["Bragg_cross"]                 # VH
    l1b_out['dop_vel_bragg_cross_me'].loc[{'sat':'HB'}] = dop_me2["Bragg_cross"]                 # VH
    
    # Other variables
    l1b_out['q']                                        = (['az', 'grg'], q)
    l1b_out['fetch']                                    = (['az', 'grg'], fetch)
    l1b_out['Hs']                                       = (['az', 'grg'], Hs)
    l1b_out['k_p']                                      = (['az', 'grg'], k_p)

    # The Doppler velocity from the currents are added here
    # We assume it doesn't carry any polarimetric signature
    tsc_dop = np.zeros((SHP[0], SHP[1], 3))
    
    if add_current_Doppler:
        # Add TSC Doppler
        wl = 2 * np.pi / k0
        a = np.zeros(obs_geo_concordia._inc_m.shape + (3, 2))
        a[..., 0, 0] = - 2 / wl * np.sin(obs_geo_concordia._inc_m)
        a[..., 1, 0] = - 1 / wl * (np.sin(obs_geo_concordia._inc_m) + np.sin(obs_geo_concordia.inc_b) * np.cos(obs_geo_concordia.bist_ang))
        a[..., 1, 1] = 1 / wl * np.sin(obs_geo_concordia.inc_b) * np.sin(obs_geo_concordia.bist_ang)

        a[..., 2, 0] = - 1 / wl * (np.sin(obs_geo_discordia._inc_m) + np.sin(obs_geo_discordia.inc_b) * np.cos(obs_geo_discordia.bist_ang))
        a[..., 2, 1] = 1 / wl * np.sin(obs_geo_discordia.inc_b) * np.sin(obs_geo_discordia.bist_ang)
        tsc = np.stack([model['tsc_u'], model['tsc_v']], axis=-1)
        tsc_dop = np.einsum('...ij,...j->...i', a, tsc)

    l1b_out['wave_dop']    = l1b_out['dop']
    l1b_out['wave_xdop']   = l1b_out['xdop']
    l1b_out['tsc_dop']     = (['az', 'grg', 'sat'], tsc_dop)
    l1b_out['dop']         = l1b_out['wave_dop'] + l1b_out['tsc_dop']
    l1b_out['xdop']        = l1b_out['wave_xdop'] + l1b_out['tsc_dop']

    # Pixels masked in the input scene (land, boundaries, low wind) were skipped or
    # only filled by column-wise operations, so explicitly set them to NaN
    valid = xr.DataArray(np.isfinite(model["wnd_norm"]), dims=('az', 'grg'))
    l1b_out = l1b_out.where(valid)

    return l1b_out


# FIXME move this to instrument/something
def add_noise(l1b_in, par, dic_geom: dict):
    """Add the configured instrument and acquisition errors to L1b data.

    Parameters
    ----------
    l1b_in : xarray.Dataset
        Noise-free L1b backscatter and Doppler variables.
    par : drama.io.cfg.ConfigFile
        Configuration defining resolution, acquisition mode, and error inputs.
    dic_geom : dict
        Geometry and radar-performance objects, cached here for reuse.

    Returns
    -------
    xarray.Dataset
        L1b dataset with simulated noise and error variables.

    In wave mode the errors of ``RadarModel`` are applied at the L1b posting.
    In the other modes the bursts are simulated with ``TOPSAcquisitions`` at a
    200 m posting, stitched, and filtered back to the L1b grid with a Gaussian
    whose full width at half maximum is one L1b pixel; the standard deviations
    are scaled by the same filter. Both modes add the clock-synchronization
    error and return the same variables. Noise is then added to the M-m
    covariance (``add_cov_noise``) and the cross-pol Doppler
    (``add_xdop_noise``). ``l1b_in`` is modified in place.
    """
    
    if "bist_ang" not in l1b_in.coords or "bist_ang" not in l1b_in:
        l1b_in['bist_ang'] = -l1b_in['phi_s']
        l1b_in = l1b_in.set_coords('bist_ang')
    
    nrcs    = l1b_in['nrcs']
    dop     = l1b_in['dop']
    dx      = getattr(par,'l1_resolution')
    f0      = getattr(par,'f0')
    
    if "obs_geo" in dic_geom.keys():
        obs_geo = dic_geom["obs_geo"]
    else:
        # REVIEW recall that build_geometry returns three ObsGeos, one for each
        # companion but for now we are only using one for the noise
        obs_geo, _, _ = obs_tools.build_geometry(par.parfile, par.incident_angle, dau=par.dau,
                                              ascending=getattr(par,'ascending',True))
        dic_geom["obs_geo"] = obs_geo

    if "fstr_dual" in dic_geom.keys():
        fstr_dual = dic_geom["fstr_dual"]
        fstr_ati = dic_geom["fstr_ati"]
        fstr_s1 = dic_geom["fstr_s1"]
    else:
        fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)
        dic_geom["fstr_dual"] = fstr_dual
        dic_geom["fstr_ati"] = fstr_ati
        dic_geom["fstr_s1"] = fstr_s1
    
    if getattr(par,'mode') == 'WM':
        # REVIEW I'm only passing one of the two ObsGeos. Should we
        # consider both geometries for the noise?
        radarm = RadarModel(
            obs_geo.concordia,
            fstr_s1,
            fstr_dual,
            fstr_ati,
            par=par,
            az_res=getattr(par,'az_res'),
            prod_res=dx,
            b_ati=getattr(par,'b_ati'),
        )
        
        
        nrcs_noisy, dop_noisy = radarm.add_errors(
            nrcs, dop, f0=f0, go_to_pow=True
        )
        # Number of looks of the std_nrcs from RadarModel.sigma_nrcs
        n_eff   = dx**2 / (radarm.az_res * radarm.grg_res)
        for sat in ('S1', 'HA', 'HB'):
            nrcs_noisy['nrcs'].loc[{'sat': sat}] /= radarm.gain_err_fact(sat)

        # Zero-Doppler time of each line, defined as in TOPSAcquisitions.get_burst
        # (az_offset = 0). Wave mode has no bursts, so the sensing time of a pixel is
        # its zero-Doppler time. The TOPS model is only used for the synchronization error.
        tops_parameters = TOPS.tops_parameters(l1b_in['latitude'].values, getattr(par, 'mission_config_file'))
        azimuth_time    = l1b_in['az'].values / tops_parameters.mean_ground_rectilinear_v()
        sensing_time    = np.broadcast_to(azimuth_time[:, np.newaxis], (l1b_in.sizes['az'], l1b_in.sizes['grg']))

        sync_input  = xr.Dataset({
                'sensing_time': (('az', 'grg'), sensing_time),
            },
            coords={
                'az': l1b_in['az'],
                'grg': l1b_in['grg'],
            },
        )
        tops_acqs   = TOPS.TOPSAcquisitions(tops_parameters, 0)
        sync_err    = tops_acqs.tops_synchronization_error(sync_input, par)

        # Same outputs as the TOPS branch: update l1b_in in place
        l1b_out     = l1b_in
        dims        = l1b_in['nrcs'].dims                                       # (az, grg, sat, pol)

        def to_l1b(da):
            """Align a noise-model output with the L1b sat/pol order and dims."""
            return da.sel(sat=l1b_in.sat, pol=l1b_in.pol).transpose(*dims).values

        ati_sync_err            = to_l1b(sync_err['ati_sync_err'])
        l1b_out['nrcs']         = (dims, to_l1b(nrcs_noisy['nrcs']))
        l1b_out['std_nrcs']     = (dims, to_l1b(nrcs_noisy['std_nrcs']))
        l1b_out['dop']          = (dims, to_l1b(dop_noisy['dop']) + ati_sync_err)
        l1b_out['std_dop']      = (dims, to_l1b(dop_noisy['std_dop']))
        l1b_out['ati_sync_err'] = (dims, ati_sync_err)
        l1b_out = l1b_out.assign(sensing_time=(("az", "grg"), sensing_time))
        l1b_out = l1b_out.assign_coords(azimuth_time=("az", azimuth_time))
    
    else:
    # -- Simulate the TOPS bursts and artifacts, then re-stitch the bursts back together

        # Resample the NRCS data. To see the variation and to actually have more than 
        # ~1 overlap samples between bursts we need to upsample the signal.
        # For now use a posting of 200m like in Andreas's notebook
        aasr_file = fstr_ati['aasr']
        aasr = AASRdata.from_file(aasr_file)
        posting = 200
        # posting = 1e3
        osr = int(np.round(dx/posting))

        if osr <= 1:
            # nrcs = tools.dic2xarray(dic_in,'nrcs',par)
            # dop = tools.dic2xarray(dic_in,'dop',par)

            nrcs_upsampled = nrcs
            dop_upsampled = dop

        else:
            # nrcs = tools.dic2xarray(dic_in,'nrcs',par)
            nrcs_upsampled, d_grg_new, d_az_new = resample_l1(nrcs,osr)

            # dop = tools.dic2xarray(dic_in,'dop',par)
            dop_upsampled, _, _ = resample_l1(dop,osr)

        l1_upsampled = xr.merge([nrcs_upsampled,dop_upsampled],compat='override')

        # Get the TOPS aquisition geometry
        latitude = l1b_in['latitude'].values
        parameters = TOPS.tops_parameters(latitude, getattr(par,'mission_config_file'))
        tops_acqs = TOPS.TOPSAcquisitions(
            parameters,
            0,
            fstr_s1=fstr_s1,
            fstr_dual=fstr_dual,
            fstr_ati=fstr_ati,
            aasr=aasr,
            obs_geo_normal=obs_geo,
            par=par,
        )

        # Loop over the subswaths, ex. IW1,IW2,IW3
        subswaths_noisy = []
        for i in range(1,4): 
            # Get the subswaths of the observed scene
            subswath = tops_acqs.extract_subswath(l1_upsampled, i, drop_invalid=False)

            # Find all the bursts in each subswath, add noise and system artefacts
            bursts = tops_acqs.get_noisy_bursts(subswath)
            
            # Recombine bursts back together
            subswaths_noisy.append(tops_acqs.mosaic(bursts, remove_overlap=True))
            # subswaths_noisy.append(xr.concat(bursts, dim="az"))
            subswaths_noisy[i-1] = subswaths_noisy[i-1].drop_duplicates('az')

        # Recombine subswaths together
        stitched = xr.concat(subswaths_noisy, dim="grg",join='outer',data_vars='all',coords='different',compat="equals")
        stitched = stitched.drop_duplicates('grg')
        stitched['sensing_time'] = stitched['sensing_time'].transpose()
        stitched['azimuth_time'] = stitched['azimuth_time'].transpose()

        # Add bistatic clock synchronization error
        stitched = tops_acqs.tops_synchronization_error(stitched,par)
        stitched['dop'] = stitched['dop'] + stitched['ati_sync_err']

        # CHECK THIS
        #std_sync = np.std(stitched['ati_sync_err'].to_numpy(),axis=2)
        #stitched['std_dop'] = np.sqrt(stitched['std_dop']**2 + std_sync**2)

        radarm  = tops_acqs.radarm
        # Number of looks of the burst std_nrcs (TopsModel.sigma_nrcs), at the burst posting
        n_burst = (dx / max(osr, 1))**2 / (radarm.az_res * radarm.grg_res)

        # Filter and downsample back to original resolution
        if osr <= 1:
            n_eff                    = n_burst
            l1b_out                  = l1b_in
            l1b_out['nrcs']          = stitched['nrcs']
            l1b_out['std_nrcs']      = stitched['std_nrcs']
            l1b_out['dop']           = stitched['dop']
            l1b_out['std_dop']       = stitched['std_dop']
            l1b_out['ati_sync_err']  = stitched['ati_sync_err']
            l1b_out['t_az']          = stitched['azimuth_time']

        else:
            l1b_out     = l1b_in
            dims        = l1b_in['nrcs'].dims                                   # (az, grg, sat, pol)

            # Gaussian filter width in fine-grid samples. A 2-D Gaussian of width sigma
            # reduces the std of white noise by 2*sqrt(pi)*sigma, so the fine-grid stds
            # are scaled by that factor to describe the noise left in the filtered data.
            sigma       = tools.fwhm_to_sigma(osr)
            std_fac     = 2 * np.sqrt(np.pi) * sigma
            n_eff       = n_burst * std_fac**2

            def smooth(da):
                """NaN-aware Gaussian filter over az and grg."""
                axes = (da.get_axis_num('az'), da.get_axis_num('grg'))
                return da.copy(data=tools.nan_gaussian_filter(da.values, sigma, axes=axes))

            def to_l1b(da):
                """Sample a fine-grid field at the L1b pixel centres, by coordinate."""
                da = da.interp(az=l1b_in.az, grg=l1b_in.grg, method="linear",
                               kwargs={"fill_value": "extrapolate"})
                return da.sel(sat=l1b_in.sat, pol=l1b_in.pol).transpose(*dims).values

            l1b_out['nrcs']         = (dims, to_l1b(smooth(stitched['nrcs'])))
            l1b_out['std_nrcs']     = (dims, to_l1b(stitched['std_nrcs']) / std_fac)
            l1b_out['dop']          = (dims, to_l1b(smooth(stitched['dop'])))
            l1b_out['std_dop']      = (dims, to_l1b(stitched['std_dop']) / std_fac)
            l1b_out['ati_sync_err'] = (dims, to_l1b(stitched['ati_sync_err']))

            # CHECK: make sure interpolation over discontinuous jumps doesn't mess up, maybe use 'nearest'
            sensing_time = stitched.sensing_time.interp_like(l1b_out, method="linear", kwargs={"fill_value": "extrapolate"})
            l1b_out = l1b_out.assign(sensing_time=(("az","grg"), sensing_time.data))

            # Azimuth time is independent of range, so only keep a 1D record
            azimuth_time = stitched['azimuth_time']
            if 'grg' in azimuth_time.dims:
                azimuth_time = azimuth_time.isel(grg=0)
            azimuth_time = azimuth_time.interp(az=l1b_in.az, method="linear",
                                               kwargs={"fill_value": "extrapolate"})
            l1b_out = l1b_out.assign_coords(azimuth_time=("az", azimuth_time.values))

    l1b_out.attrs['noise'] = 1

    # Noise and calibration error in the M-m cross-covariance and the cross-pol Doppler
    cov_noisy, cov_std = radarm.add_cov_noise(
        l1b_in['cov_r'].values + 1j*l1b_in['cov_i'].values,
        l1b_out['std_nrcs'].sel(pol='M').values,
        l1b_out['std_nrcs'].sel(pol='m').values,
        n_eff,
        l1b_in.sat.values,
    )
    xdop_noisy, xdop_std = radarm.add_xdop_noise(
        l1b_in['xdop'].values,
        l1b_out['std_dop'].sel(pol='M').values,
        l1b_out['std_dop'].sel(pol='m').values,
    )

    l1b_out['cov_r']    = (('az','grg','sat'), np.real(cov_noisy))
    l1b_out['cov_i']    = (('az','grg','sat'), np.imag(cov_noisy))
    l1b_out['xdop']     = (('az','grg','sat'), xdop_noisy)
    l1b_out['xdop_std'] = (('az','grg','sat'), xdop_std)
    l1b_out = l1b_out.assign({'std_cov': (('az','grg','sat'), cov_std)})
    l1b_out = l1b_out.rename({'azimuth_time':'t_az'})

    return l1b_out

def resample_l1(data,osr):
    """Upsample an L1 field in azimuth and ground range.

    Parameters
    ----------
    data : xarray.DataArray
        Field on ``(az, grg, sat, pol)``.
    osr : int
        Oversampling ratio applied to both spatial dimensions.

    Returns
    -------
    da_resampled : xarray.DataArray
        Linearly interpolated field on the finer grid, with ``resolution`` and
        ``posting`` attributes in metres.
    d_grg_new : float
        New ground-range posting in metres.
    d_az_new : float
        New azimuth posting in metres.

    Each input pixel is split into ``osr`` samples per dimension, centred on the
    input pixel centre, so the fine grid stays registered to the input grid. The
    outer half pixel is linearly extrapolated.
    """
    grg             = data.grg.to_numpy()
    az              = data.az.to_numpy()
    d_grg_new       = (grg[1] - grg[0]) / osr
    d_az_new        = (az[1] - az[0]) / osr

    offsets = np.arange(osr) - (osr - 1) / 2
    az_new  = (az[:, np.newaxis] + offsets * d_az_new).ravel()
    grg_new = (grg[:, np.newaxis] + offsets * d_grg_new).ravel()

    extrap          = {"fill_value": "extrapolate"}
    da_resampled    = (data.interp(az=az_new, method="linear", kwargs=extrap)
                           .interp(grg=grg_new, method="linear", kwargs=extrap))

    da_resampled = da_resampled.assign_attrs(
        resolution=(az[1] - az[0]), resolution_units="m", posting=d_az_new, posting_units="m"
    )
    return da_resampled, d_grg_new, d_az_new
