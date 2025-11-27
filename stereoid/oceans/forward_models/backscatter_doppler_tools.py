import logging
from collections import namedtuple
from typing import Tuple, Optional

import numpy as np
from scipy import signal
import xarray as xr
from scipy.ndimage import zoom
from scipy.ndimage import gaussian_filter

import drama.utils.resample as dr_resample
from drama.performance.sar.azimuth_performance import mode_from_conf
from drama.io import cfg as cfg
from drama.performance.sar import SARModeFromCfg, AASRdata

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
    bist_ang = obs_geo.swth_geo.inc2bistatic_angle_az(inc_tx)
    inc_rx = obs_geo.swth_geo.inc2slave_inc(inc_tx)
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
    mod_transfer,
    wn,
    par,
):
    """Polarimetric bistatic backscatter and Doppler
    Parameters:
    -----------
    ws: wavespectra
        Wave spectra object from SWAN or None
    Model data: dict
        Model dict that contains tsc_u, tsc_v, wnd_u, wnd_v, wnd_norm, wnd_dir
                                 sst, anomalies,
    obs_geo: ObsGeo
        Geometry of Sentinel1, Companions
    mod_transfer: dict
        Modulation transfer function
    wn: dict
        Wave number
    txpol = 'V': str
        polarization of Sentinel1
    rxpol = 'mM': str
        polarization of companions
    swell = True: bool
        Compute swell
    spec_type = "SWAN": str
        Spectrum type, SWAN or LUT
    progress_bar = True: bool
        Activate / deactivate progress bar
    fetch = 100e3: float
        Fetch length in m
    k_l = None: float
        Separating wave number for merging the long and short wave spectra.
    f0 = 5.45e9: float
        Radar centre frequency
    """
    # TODO: also this needs to be refactored, California should not be
    # in name of file, also wrappers is questionable probably the wrappers
    # should go to the forward_models directory, as they are part of the
    # RIM
    
    f0                      = getattr(par,'f0')
    txpol                   = getattr(par,'txpol')
    rxpol                   = getattr(par,'rxpolbase')
    swell                   = False
    spec_type               = getattr(par,'spec_type_doppler_backscatter')
    spec_model              = getattr(par,'spec_model')
    short_wave_spec_type    = 'polar'
    fetch                   = getattr(par,'fetch')
    k_l                     = getattr(par,'k_l')
    add_current_Doppler     = getattr(par,'add_current_Doppler')
    progress_bar            = getattr(par,'progress_bar')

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
             "S1": np.zeros(SHP, dtype=complex),
             "HA": np.zeros(SHP, dtype=complex),
             "HB": np.zeros(SHP, dtype=complex),
    }
    
    for key in nrcsd.keys():
        geom[key] = {"incidence": np.zeros((SHP[0])), "other": np.zeros((SHP[0]))}
        if key == "S1":
            # Here for now I chose to use H/V for S1, but we could also just stay with I (=H) and O (=V)
            nrcsd[key] = {"H": np.zeros(SHP), "V": np.zeros(SHP)}
            dopd[key]  = {"H": np.zeros(SHP), "V": np.zeros(SHP)}
        else:
            nrcsd[key] = {polbase[0]: np.zeros(SHP), polbase[1]: np.zeros(SHP)}
            dopd[key]  = {polbase[0]: np.zeros(SHP), polbase[1]: np.zeros(SHP)}

    # Change reference for direction of waves from SWAN:
    nwnd_mean = np.mean(model["wnd_norm"])
    tools.print_info_spec(spec_type)
    (obs_geo_concordia, obs_geo_discordia) = (obs_geo_trio.concordia,obs_geo_trio.discordia)
    inc_out = np.zeros((SHP[1]))
    
    # loop over all pixels
    # goes over each column (x-direction)
    k0 = np.pi * 2 * f0 / co.c
    for j in tools.progress(0, SHP[1], step=1, progress_bar=progress_bar):

        # we use the griddata interpolator to rotate the spectrum
        # in azimuth this is always more-or-less the same, so we can use the same indices

        # read transmitter and receivers incident and bistatic angles
        (obs_geo_c_angles_j,obs_geo_d_angles_j) = (obs_geo_trio.concordia.get_angles_at_index([0, j]), 
                                                   obs_geo_trio.discordia.get_angles_at_index([0, j]))

        # for both the trailing and heading satellite we compute the monostatic equivalent geometry
        # this is required for the correct computation of backscatter and Doppler (which includes a rotation of the spectrum)
        # relevant variables are:
        # - 'bistatic_angle_me(_d)': wrongly named, it is the angle between the ground-range direction and 'cross-track'
        # - 'inc_me(_d)': monostatic equivalent incidence angle
        # - 'kr_c/d': the effective range-projected wavelength (will not change too much)
        inc_tx = obs_geo_c_angles_j.inc_m
        
        # HA/Concordia (leading): monstatic equivalent angles and wavenumbers
        inc_me = obs_geo_concordia.swth_geo.inc2me_inc(inc_tx)
        
        if short_wave_spec_type != 'polar':
            bistatic_angle_me, vtx_h, wts_h = rotation_companion(obs_geo_concordia, inc_tx,  wn)
        else:
            inc_rx = obs_geo_c_angles_j.inc_b
            bist_ang = obs_geo_c_angles_j.bist_ang
            bistatic_angle_me = np.arctan2(np.sin(bist_ang) * np.sin(inc_rx),
                                          (np.sin(inc_tx) + np.cos(bist_ang) * np.sin(inc_rx)))
        
        obs_geo_me_angles = ObsGeoAngles(inc_me, None, bistatic_angle_me)
        kr_c = k0 * obs_geo_concordia.swth_geo.inc2me_k_scaling(inc_tx)
        
        # HB/Discordia (trailing): monstatic equivalent angles and wavenumbers
        inc_me_d = obs_geo_discordia.swth_geo.inc2me_inc(inc_tx)
        
        if short_wave_spec_type != 'polar':
            bistatic_angle_me_d, vtx_t, wts_t = rotation_companion(obs_geo_discordia, inc_tx,  wn)
        else:
            inc_rx = obs_geo_d_angles_j.inc_b
            bist_ang = obs_geo_d_angles_j.bist_ang
            bistatic_angle_me_d = np.arctan2(np.sin(bist_ang) * np.sin(inc_rx),
                                            (np.sin(inc_tx) + np.cos(bist_ang) * np.sin(inc_rx)))
        
        obs_geo_me_angles_d = ObsGeoAngles(inc_me_d, None, bistatic_angle_me_d)
        kr_d = k0 * obs_geo_discordia.swth_geo.inc2me_k_scaling(inc_tx)

        for i in range(0, SHP[0]):  # goes over each row (y-direction)

            # computes a wind-wave spectrum (or what we refer to as short waves) for each pixel on a non-linear wavenumber grid
            # we have now the option to do this Cartesian and polar, polar is recommended for numerical purposes
            B, S = spec_tools.compute_spec(
                ws,
                wn,
                model,
                SHP,
                spec_type,
                spec_model,
                mod_transfer, 
                (i, j), 
                fetch=fetch, 
                k_l=k_l,
                short_wave_spec_type=short_wave_spec_type)

            # wsplt.plot_wavenumber_spectra(S, wn['k'], wn['phi'])

            # - monostatic - #
            # the monostatic wrapper computes monostatic backscatter, Doppler and the wave breaking fraction
            # backscatter and Doppler are subdivided in specular, breaking, Bragg and 'cross' contributions
            # the sum of all contributions is taken later
            # we input two times the local wind, which is a bit of a legacy issue, but leave it in for now, it will give use some flexibility
            wnd_dir = model["wnd_dir"][i, j]
            nwnd_local = model["wnd_norm"][i, j]

            # call the monostatic wrapper
            if short_wave_spec_type == 'polar':
                bkscatt = wrappers.backscatter_Doppler_mono_polar
                ij_smono, ij_dmono, qij = bkscatt(
                    S,
                    wn["k"],
                    wn["phi"],
                    wnd_dir,
                    obs_geo_c_angles_j,
                    nwnd_local,
                    fetch,
                    k_r=k0,
                    degrees=False,
                    u10_local=nwnd_local,
                    pol=txpol,
                )
            else:
                print("Warning! Using Cartesian spectrum might give numerical issues!")
                bkscatt = wrappers.backscatter_Doppler_mono
                ij_smono, ij_dmono, qij = bkscatt(
                    S,
                    wn["k_x"],
                    wn["k_y"],
                    wn["dks"],
                    wnd_dir,
                    obs_geo_c_angles_j,
                    nwnd_local,
                    fetch=fetch,
                    k_r=k0,
                    degrees=False,
                    u10_local=nwnd_local,
                    pol=txpol,
                )
            for key in nrcs_mono.keys():
                nrcs_mono[key][i, j] = ij_smono[key]
                dop_mono[key][i, j] = ij_dmono[key]
            q[i, j] = qij

            if spec_model == 'WW3':
                if 'lat' in ws.dims:
                    E = ws.efth.sel(lat=model['lat'][i,j], lon=model['lon'][i,j], method='nearest').values
                elif 'lat' in ws.coords:
                    E = ws.efth.isel(station=((ws.lat - model['lat'][i,j])**2 + (ws.lon - model['lon'][i,j])**2).argmin().item()).values
                else:
                    raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
                
                # this tells you what is getting indexed (for debugging)
                lat_vals = ws.lat.values
                lon_vals = ws.lon.values

                lat_idx = np.argmin(np.abs(lat_vals -  model['lat'][i, j]))
                lon_idx = np.argmin(np.abs(lon_vals -  model['lon'][i, j]))
                
            else: 
                E =  ws.efth[0, j + i * SHP[1], :, :].values
            
            # Check if the magnitudes make sense
            # Estimate the fetch and SWH
            flat_index = E.argmax()
            m, n = np.unravel_index(flat_index, E.shape)
            idxs = {dim: ws[dim][idx].item() for dim, idx in zip(('freq','dir'), (m, n))}
            omega_max = 2*np.pi*idxs['freq']
            k_p = omega_max**2 / 9.81
            lambda_p = 2*np.pi/k_p
            omega_n = omega_max * nwnd_local / 9.81
            omega0 = 15
            qf = -0.275
            fetch_n = (omega_n/omega0)**(1/qf)
            fetch = (fetch_n*nwnd_local**2)/9.81
            
            # Estimate significant wave height
            Ef = np.trapz(E, ws.dir.values, axis=1)
            m0 = np.trapz(Ef, ws.freq.values)
            Hs = 4 * np.sqrt(m0) 

            if 'wave_breaking' in model.keys():
                q_model = model['wave_breaking'][i,j]
            

            # for debugging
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
            if short_wave_spec_type == 'polar':
                wn["S"] = S
                Sb=obs_tools.compute_rotation_polar(bistatic_angle_me, wn)
                # call the bistatic wrapper
                # bkscatt = wrappers.backscatter_Doppler_bistatic
                bkscatt = wrappers.backscatter_Doppler_monoeq_polar
                # TODO: here we will need to pass the actual monostatic equivalent
                # angle of incidence
                # AT: REVIEW passing the monostatic equivalent inc angle
                ij_sbi, ij_dbi = bkscatt(
                    Sb,
                    wn["k"],
                    wn["phi"],
                    wnd_dir + bistatic_angle_me,
                    obs_geo_me_angles,
                    obs_geo_c_angles_j,
                    nwnd_local,
                    fetch,
                    'V',
                    degrees=False,
                    k_r=kr_c,
                    u10_local=nwnd_local,
                )
            else:
                print("Warning! Using Cartesian spectrum might give numerical issues!")
                Sb = wrappers.interpolate(S.flatten(), vtx_h, wts_h)
                Sb = Sb.reshape(wn["k"].shape)
                # call the bistatic wrapper
                # bkscatt = wrappers.backscatter_Doppler_bistatic
                bkscatt = wrappers.backscatter_Doppler_monoeq
                # TODO: here we will need to pass the actual monostatic equivalent
                # angle of incidence
                # AT: REVIEW passing the monostatic equivalent inc angle
                ij_sbi, ij_dbi = bkscatt(
                    Sb,
                    wn["k_x"],
                    wn["k_y"],
                    wn["dks"],
                    wnd_dir + bistatic_angle_me,
                    obs_geo_me_angles,
                    obs_geo_c_angles_j,
                    nwnd_local,
                    fetch,
                    'V',
                    degrees=False,
                    k_r=kr_c,
                    u10_local=nwnd_local,
                )


            for key in nrcs_me1.keys():
                nrcs_me1[key][i, j] = ij_sbi[key]
            for key in dop_me1.keys():
                dop_me1[key][i, j] = ij_dbi[key]

            # - bistatic trailing (HB) - #
            # Analog to the bistatic heading scatter and Doppler
            # rotate the spectrum
            if short_wave_spec_type == 'polar':
                #wn["S"] = S
                Sb=obs_tools.compute_rotation_polar(bistatic_angle_me_d, wn)
                # call the bistatic wrapper
                # bkscatt = wrappers.backscatter_Doppler_bistatic
                bkscatt = wrappers.backscatter_Doppler_monoeq_polar
                # TODO: here we will need to pass the actual monostatic equivalent
                # angle of incidence
                # AT: REVIEW passing the monostatic equivalent inc angle
                ij_sbi, ij_dbi = bkscatt(
                    Sb,
                    wn["k"],
                    wn["phi"],
                    wnd_dir + bistatic_angle_me_d,
                    obs_geo_me_angles_d,
                    obs_geo_d_angles_j,
                    nwnd_local,
                    fetch,
                    'V',
                    degrees=False,
                    k_r=kr_c,
                    u10_local=nwnd_local,
                )
            else:
                Sb = wrappers.interpolate(S.flatten(), vtx_t, wts_t)
                Sb = Sb.reshape(wn["k"].shape)
                # call the bistatic wrapper
                # bkscatt = wrappers.backscatter_Doppler_bistatic
                bkscatt = wrappers.backscatter_Doppler_monoeq
                # TODO: here we will need to pass the actual monostatic equivalent
                # angle of incidence
                # AT: REVIEW passing the monostatic equivalent inc angle
                ij_sbi, ij_dbi = bkscatt(
                    Sb,
                    wn["k_x"],
                    wn["k_y"],
                    wn["dks"],
                    wnd_dir + bistatic_angle_me_d,
                    obs_geo_me_angles_d,
                    obs_geo_d_angles_j,
                    nwnd_mean,
                    fetch,
                    'V',
                    degrees=False,
                    k_r=kr_c,
                    u10_local=nwnd_local,
                )

            for key in nrcs_me2.keys():
                nrcs_me2[key][i, j] = ij_sbi[key]
            for key in dop_me2.keys():
                dop_me2[key][i, j] = ij_dbi[key]


        # Polarimetry is handled by separating three contributions:
        # - regular (Bragg) scattering
        # - specular type scattering (specular and wave breaking)
        # - cross-pol
        # Here I have a fixed geometry, i.e. all point are at the same range
        # LIST_BI =['Bragg', 'specular', 'wave_breaking', 'Bragg_cross',
        #          'specular_cross', 'wave_breaking_cross']
        
        # --- HA ---
        sigma_r = nrcs_me1["Bragg"][:, j]
        sigma_s = nrcs_me1["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]
        sigma_cp = nrcs_me1["wave_breaking_cross"][:, j]
        cov_bi1 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_concordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
        )
        # PLD: we compute a phasor with the amplitude set by the corresponding NRCS
        # and a small phase proportional to the Doppler velocity of the component
        # The factor 100 is arbitrary, but it should be fine
        # wdop_r_MM   = sigma_r * np.exp(1j * dop_me1["Bragg_vv"][:, j] / 100)
        # wdop_r_mm   = sigma_r * np.exp(1j * dop_me1["Bragg_hh"][:, j] / 100)
        # wdop_s      = (nrcs_me1["specular"][:, j] * np.exp(1j * dop_me1["specular"][:, j] / 100 ) 
        #             +  nrcs_me1["wave_breaking"][:, j] * np.exp(1j * dop_me1["wave_breaking"][:, j] / 100))
        # wdop_cp     = (nrcs_me1["wave_breaking_cross"][:, j] * np.exp(1j * dop_me1["wave_breaking_cross"][:, j] / 100))
        # PLD (29/10/2025): Alternative way to compute the phase contributions
        # We compute the phases and pass them to monoeq2bistatic, which now take them as input
        # and applies them internally
        
        dphase_vv_r = dop_me1["Bragg_vv"][:, j] / 100
        dphase_hh_r = dop_me1["Bragg_hh"][:, j] / 100
        dphase_s    = (nrcs_me1["specular"][:, j] * dop_me1["specular"][:, j]  +  
                       nrcs_me1["wave_breaking"][:, j] * dop_me1["wave_breaking"][:, j]) / (nrcs_me1["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]) / 100
        
        dphase_cp   = dop_me1["wave_breaking_cross"][:, j] / 100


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
        )

        # NRCS and Doppler come from the (scattering) covariance matrices
        # Note that ground-projected Doppler velocity has to be 'unlogged'
        # The Doppler velocity is then converted to Doppler frequency [Hz]
        nrcsd["HA"][polbase[0]][:, j]   = cov_bi1[:, 0, 0]
        nrcsd["HA"][polbase[1]][:, j]   = cov_bi1[:, 1, 1]
        dopd["HA"][polbase[0]][:, j]    = np.angle(xcov_bi1[:, 0, 0]) * (-100) * kr_c / np.pi * np.sin(inc_me)
        dopd["HA"][polbase[1]][:, j]    = np.angle(xcov_bi1[:, 1, 1]) * (-100) * kr_c / np.pi * np.sin(inc_me)
        covd["HA"][:, j]                = cov_bi1[:, 0, 1]

        # --- HB ---
        # Polarimetry for HB is equivalent to the first (but with different geometry)
        sigma_r     = nrcs_me2["Bragg"][:, j]
        sigma_s     = nrcs_me2["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]
        sigma_cp    = nrcs_me2["wave_breaking_cross"][:, j]

        cov_bi2 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_discordia.swth_geo,
            txpol=txpol,
            rxpol=rxpol,
            method="fp",
        )
        # wdop_r_MM   = sigma_r * np.exp(1j * dop_me2["Bragg_vv"][:, j] / 100)
        # wdop_r_mm   = sigma_r * np.exp(1j * dop_me2["Bragg_hh"][:, j] / 100)
        # wdop_s      = (nrcs_me2["specular"][:, j] * np.exp(1j * dop_me2["specular"][:, j] / 100) 
        #             +  nrcs_me2["wave_breaking"][:, j] * np.exp(1j * dop_me2["wave_breaking"][:, j] / 100))
        # wdop_cp     = nrcs_me2["wave_breaking_cross"][:, j] * np.exp(1j * dop_me2["wave_breaking_cross"][:, j] / 100)
        dphase_vv_r = dop_me2["Bragg_vv"][:, j] / 100
        dphase_hh_r = dop_me2["Bragg_hh"][:, j] / 100
        dphase_s    = (nrcs_me2["specular"][:, j] * dop_me2["specular"][:, j]  +  
                       nrcs_me2["wave_breaking"][:, j] * dop_me2["wave_breaking"][:, j]) / (nrcs_me2["specular"][:, j] + nrcs_me2["wave_breaking"][:, j]) / 100
        
        dphase_cp   = dop_me2["wave_breaking_cross"][:, j] / 100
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
        )

        # NRCS and Doppler come from the (scattering) covariance matrices
        nrcsd["HB"][polbase[0]][:, j]   = cov_bi2[:, 0, 0]
        nrcsd["HB"][polbase[1]][:, j]   = cov_bi2[:, 1, 1]
        dopd["HB"][polbase[0]][:, j]    = np.angle(xcov_bi2[:, 0, 0]) * (-100) * kr_d/ np.pi * np.sin(inc_me_d)
        dopd["HB"][polbase[1]][:, j]    = np.angle(xcov_bi2[:, 1, 1]) * (-100) * kr_d/ np.pi * np.sin(inc_me_d)
        covd["HB"][:, j]                = cov_bi2[:, 0, 1]

    # The integral scattering and Doppler for the monostatic
    if txpol == "V" or txpol == "v":
        nrcsd["S1"]["H"]    = nrcs_mono["wave_breaking_cross"]*q
        nrcsd["S1"]["V"]    = (nrcs_mono["Bragg"] + nrcs_mono["specular"]) * (1 - q) + nrcs_mono["wave_breaking"] * q
        dopd["S1"]["H"]     = (-dop_mono["wave_breaking_cross"] * k0 / np.pi * np.sin(obs_geo_concordia._inc_m))
        dopd["S1"]["V"]     = ((-dop_mono["Bragg"] - dop_mono["specular"]) - dop_mono["wave_breaking"])* k0 / np.pi * np.sin(obs_geo_concordia._inc_m)
        
    else:
        print('Warning! For now only use V transmission!')
        nrcsd["S1"]["V"]    = nrcs_mono["wave_breaking_cross"] * q
        nrcsd["S1"]["H"]    = (nrcs_mono["Bragg"] + nrcs_mono["specular"]) * (1 - q) + nrcs_mono["wave_breaking"] * q
        dopd["S1"]["V"]     = -dop_mono["wave_breaking_cross"] * k0 / np.pi * np.sin(obs_geo_concordia._inc_m)
        dopd["S1"]["H"]     = ((-dop_mono["Bragg"] - dop_mono["specular"]) - dop_mono["wave_breaking"]) * k0 / np.pi * np.sin(obs_geo_concordia._inc_m)
    
    # Define the output dataset
    incidence = np.stack((
        obs_geo_trio.concordia.inc_m[0], 
        obs_geo_trio.concordia.inc_b[0],
        obs_geo_trio.discordia.inc_b[0]), axis=-1)
    
    bist_ang = np.stack((
        np.zeros_like(obs_geo_trio.concordia.bist_ang[0]), 
        obs_geo_trio.concordia.bist_ang[0],
        obs_geo_trio.discordia.bist_ang[0]), axis=-1)

    # Note, we use pol incides 'm' and 'M' in the dataset, with the understanding that 
    # 'm' = 'H' and 'M' = 'V' for S-1
    l1b_out = xr.Dataset(  
        data_vars={
            'nrcs': (('az','grg','sat','pol'), np.zeros((SHP[0], SHP[1], 3, 2))),
            'nrcs_bragg': (('az','grg','sat'), np.zeros((SHP[0], SHP[1], 3))),
            'nrcs_specular': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_wb': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'nrcs_wb_cross': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'wave_dop': (('az','grg','sat','pol'), np.zeros((SHP[0],SHP[1], 3, 2))),
            'dop_bragg': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_bragg_vv': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_bragg_hh': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_specular': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_wb': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'dop_wb_cross': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'cov_r': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'cov_i': (('az','grg','sat'), np.zeros((SHP[0],SHP[1], 3))),
            'q': (('az','grg'), np.zeros((SHP[0],SHP[1]))),
        },
        coords={
            "az": model['az'], 
            "grg": model['grg'], 
            "sat": ['S1','HA','HB'],
            "pol": ['m','M'],
            "latitude":(("az","grg"),model['lat']), 
            "longitude":(("az","grg"),model['lon']),
            "inc": (("grg","sat"), incidence),
            "bist_ang": (("grg","sat"), bist_ang),
        },
    )
    
    # Bistatic NRCS    
    l1b_out['nrcs'].loc[{'sat':'S1','pol':'M'}] = nrcsd["S1"]["V"]
    l1b_out['nrcs'].loc[{'sat':'S1','pol':'m'}] = nrcsd["S1"]["H"]
    l1b_out['nrcs'].loc[{'sat':'HA','pol':'M'}] = nrcsd["HA"]["M"]
    l1b_out['nrcs'].loc[{'sat':'HA','pol':'m'}] = nrcsd["HA"]["m"]
    l1b_out['nrcs'].loc[{'sat':'HB','pol':'M'}] = nrcsd["HB"]["M"]
    l1b_out['nrcs'].loc[{'sat':'HB','pol':'m'}] = nrcsd["HB"]["m"]
    
    # NRCS monstatic equivalents & components
    l1b_out['nrcs_bragg'].loc[{'sat':'S1'}] = nrcs_mono["Bragg"]
    l1b_out['nrcs_bragg'].loc[{'sat':'HA'}] = nrcs_me1["Bragg"]
    l1b_out['nrcs_bragg'].loc[{'sat':'HB'}] = nrcs_me2["Bragg"]
    l1b_out['nrcs_specular'].loc[{'sat':'S1'}] = nrcs_mono["specular"]
    l1b_out['nrcs_specular'].loc[{'sat':'HA'}] = nrcs_me1["specular"]
    l1b_out['nrcs_specular'].loc[{'sat':'HB'}] = nrcs_me2["specular"]
    l1b_out['nrcs_wb'].loc[{'sat':'S1'}] = nrcs_mono["wave_breaking"]
    l1b_out['nrcs_wb'].loc[{'sat':'HA'}] = nrcs_me1["wave_breaking"]
    l1b_out['nrcs_wb'].loc[{'sat':'HB'}] = nrcs_me2["wave_breaking"]
    l1b_out['nrcs_wb_cross'].loc[{'sat':'S1'}] = nrcs_mono["wave_breaking_cross"]
    l1b_out['nrcs_wb_cross'].loc[{'sat':'HA'}] = nrcs_me1["wave_breaking_cross"]
    l1b_out['nrcs_wb_cross'].loc[{'sat':'HB'}] = nrcs_me2["wave_breaking_cross"]
    
    # Bistatic Doppler    
    l1b_out['dop'].loc[{'sat':'S1','pol':'M'}] = dopd["S1"]["V"]
    l1b_out['dop'].loc[{'sat':'S1','pol':'m'}] = dopd["S1"]["H"]
    l1b_out['dop'].loc[{'sat':'HA','pol':'M'}] = dopd["HA"]["M"]
    l1b_out['dop'].loc[{'sat':'HA','pol':'m'}] = dopd["HA"]["m"]
    l1b_out['dop'].loc[{'sat':'HB','pol':'M'}] = dopd["HB"]["M"]
    l1b_out['dop'].loc[{'sat':'HB','pol':'m'}] = dopd["HB"]["m"]
    
    # Doppler monostatic equivalents/components
    l1b_out['dop_bragg'].loc[{'sat':'S1'}] = dop_mono["Bragg"]
    l1b_out['dop_bragg_vv'].loc[{'sat':'HA'}] = dop_me1["Bragg_vv"]
    l1b_out['dop_bragg_vv'].loc[{'sat':'HB'}] = dop_me2["Bragg_vv"]
    l1b_out['dop_bragg_hh'].loc[{'sat':'HA'}] = dop_me1["Bragg_hh"]
    l1b_out['dop_bragg_hh'].loc[{'sat':'HB'}] = dop_me2["Bragg_hh"]
    l1b_out['dop_specular'].loc[{'sat':'S1'}] = dop_mono["specular"]
    l1b_out['dop_specular'].loc[{'sat':'HA'}] = dop_me1["specular"]
    l1b_out['dop_specular'].loc[{'sat':'HB'}] = dop_me2["specular"]
    l1b_out['dop_wb'].loc[{'sat':'S1'}] = dop_mono["wave_breaking"]
    l1b_out['dop_wb'].loc[{'sat':'HA'}] = dop_me1["wave_breaking"]
    l1b_out['dop_wb'].loc[{'sat':'HB'}] = dop_me2["wave_breaking"]
    l1b_out['dop_wb_cross'].loc[{'sat':'S1'}] = dop_mono["wave_breaking_cross"]
    l1b_out['dop_wb_cross'].loc[{'sat':'HA'}] = dop_me1["wave_breaking_cross"]
    l1b_out['dop_wb_cross'].loc[{'sat':'HB'}] = dop_me2["wave_breaking_cross"]
    
    # COV
    l1b_out['cov_r'].loc[{'sat':'S1'}] = np.real(covd["S1"])
    l1b_out['cov_i'].loc[{'sat':'S1'}] = np.imag(covd["S1"])
    l1b_out['cov_r'].loc[{'sat':'HA'}] = np.real(covd["HA"])
    l1b_out['cov_i'].loc[{'sat':'HA'}] = np.imag(covd["HA"])
    l1b_out['cov_r'].loc[{'sat':'HB'}] = np.real(covd["HB"])
    l1b_out['cov_i'].loc[{'sat':'HB'}] = np.imag(covd["HB"])
    
    # Other variables
    l1b_out['q'] = (['az', 'grg'], q)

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
    l1b_out['tsc_dop']     = (['az', 'grg', 'sat'], tsc_dop)
    l1b_out['dop']         = l1b_out['wave_dop'] + l1b_out['tsc_dop']

    return l1b_out


# FIXME move this to instrument/something
def add_noise(l1_in, model, par, dic_geom: dict):
    
    nrcs    = l1_in['nrcs']
    dop     = l1_in['dop']
    dx      = getattr(par,'l1_resolution')
    f0      = getattr(par,'f0')

    if "obs_geo" in dic_geom.keys():
        obs_geo = dic_geom["obs_geo"]
    else:
        # REVIEW recall that build_geometry returns three ObsGeos, one for each
        # companion but for now we are only using one for the noise
        obs_geo, _, _ = obs_tools.build_geometry(par.parfile, par.incident_angle,dau=par.dau)
        dic_geom["obs_geo"] = obs_geo

    if "frstr_dual" in dic_geom.keys():
        fstr_dual = dic_geom["fstr_dual"]
        fstr_ati = dic_geom["fstr_ati"]
        fstr_s1 = dic_geom["fstr_s1"]
    else:
        fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)
        dic_geom["fstr_dual"] = fstr_dual
        dic_geom["fstr_ati"] = fstr_ati
        dic_geom["fstr_s1"] = fstr_s1
    
    if getattr(par,'mode') == 'WM' or getattr(par,'mode') == 'IWS_test':
        # REVIEW I'm only passing one of the two ObsGeos. Should we
        # consider both geometries for the noise?
        radarm = RadarModel(
            obs_geo.concordia,
            fstr_s1,
            fstr_dual,
            fstr_ati,
            az_res=getattr(par,'az_res'),
            prod_res=dx,
            b_ati=getattr(par,'b_ati'),
        )
        nrcs_o, dop_o = radarm.add_errors(nrcs.values, dop.values, f0=f0)

        dic_o = {
            "nrcs": nrcs_o,
            "dop": dop_o,
            "model": model,
        }

        nrcs = tools.dic2xarray(dic_o,'nrcs',par)
        dop = tools.dic2xarray(dic_o,'dop',par)
        data_out = xr.merge([nrcs,dop],combine_attrs = 'no_conflicts')
    
    else:
    # -- Simulate the TOPS bursts and artifacts, then re-stitch the bursts back together

        # Resample the NRCS data. To see the variation and to actually have more than 
        # ~1 overlap samples between bursts we need to upsample the signal.
        # For now use a posting of 200m like in Andreas's notebook
        aasr_file = fstr_ati['aasr']
        aasr = AASRdata.from_file(aasr_file)
        posting = 200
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
        latitude = model['latitude']
        parameters = TOPS.tops_parameters(latitude, getattr(par,'mission_config_file'))
        tops_acqs = TOPS.TOPSAcquisitions(parameters, 0)

        # Loop over the subswaths, ex. IW1,IW2,IW3
        subswaths_noisy = []
        for i in range(1,4): 
            # Get the subswaths of the observed scene
            subswath = tops_acqs.extract_subswath(l1_upsampled, i, drop_invalid=False)

            # Find all the bursts in each subswath, add noise and system artefacts
            bursts = tops_acqs.get_noisy_bursts(
                subswath, 
                fstr_s1,
                fstr_dual,
                fstr_ati,
                aasr,
                obs_geo,  
                par)
            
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

        # Filter and downsample back to original resolution
        if osr <= 1:
            data_out = stitched

        else:
            data_out    = xr.merge([nrcs, dop],compat='override')
            ml_fac      = int(np.floor(dx/posting))
            shape_init  = [nrcs.sizes['az'],nrcs.sizes['grg']]
        
            data_out = data_out.assign(std_nrcs=(('az','grg','sat','pol'), np.nan*np.ones_like(data_out['nrcs'])))
            data_out = data_out.assign(std_dop=(('az','grg','sat','pol'), np.nan*np.ones_like(data_out['dop'])))
            data_out = data_out.assign(ati_sync_err=(('az','grg','sat','pol'), np.nan*np.ones_like(data_out['dop'])))

            # Loop over all aquisitions, interpolate and downsample
            # Ideally we could just use coarsen() for this, but it does a bad job with downsampling
            # also it will just apply a boxcar filter which we dont want
            # Divide stds by increase in multilooking factor
            for sat in stitched['nrcs'].sat:
                for pol in stitched['nrcs'].pol:
                    nrcs_filt = gaussian_filter(stitched['nrcs'].sel(sat=sat,pol=pol),ml_fac/2)
                    data_out['nrcs'].loc[{'sat': sat,'pol': pol}] = dr_resample.lincongrid2d(nrcs_filt, shape_init)

                    std_nrcs = stitched['std_nrcs'].sel(sat=sat,pol=pol).values
                    data_out['std_nrcs'].loc[{'sat': sat,'pol': pol}] = dr_resample.lincongrid2d(std_nrcs, shape_init)/np.sqrt(ml_fac)

                    dop_filt = gaussian_filter(stitched['dop'].sel(sat=sat,pol=pol),ml_fac/2)
                    data_out['dop'].loc[{'sat': sat,'pol': pol}] = dr_resample.lincongrid2d(dop_filt, shape_init)

                    std_dop = stitched['std_dop'].sel(sat=sat,pol=pol).values
                    data_out['std_dop'].loc[{'sat': sat,'pol': pol}] = dr_resample.lincongrid2d(std_dop, shape_init)/np.sqrt(ml_fac)
                
                    sync_err = stitched['ati_sync_err'].sel(sat=sat,pol=pol).to_numpy()
                    data_out['ati_sync_err'].loc[{'sat': sat,'pol': pol}] = dr_resample.lincongrid2d(sync_err, shape_init)

            # CHECK: make sure interpolation over discontinuous jumps doesn't mess up, maybe use 'nearest'
            sensing_time = stitched.sensing_time.interp_like(data_out, method="linear", kwargs={"fill_value": "extrapolate"})
            data_out = data_out.assign(sensing_time=(("az","grg"), sensing_time.data))

            # Azimuth time is independent of range, so only keep a 1D record
            azimuth_time = dr_resample.lincongrid1d(stitched['azimuth_time'][:,0].to_numpy(),shape_init[0])
            data_out = data_out.assign_coords(azimuth_time=("az", azimuth_time))

        data_out.attrs['noise'] = 1

    # Estimate noise in the cross-pol COV term
    # This assumes full correlation between polarizations. Not true, but consistent with the 
    # cov calculation in backscatter_doppler. 
    cov         = l1_in['cov_r'].values + 1j*l1_in['cov_i'].values
    cov_std     = np.sqrt(data_out['std_nrcs'].sel(pol='m').values * data_out['std_nrcs'].sel(pol='M').values)
    cov_noisy   = cov + np.random.normal(0,1,cov.shape)*cov_std/np.sqrt(2) + 1j*np.random.normal(0,1,cov.shape)*cov_std/np.sqrt(2)

    data_out['cov_r'] = (('az','grg','sat'), np.real(cov_noisy))
    data_out['cov_i'] = (('az','grg','sat'), np.imag(cov_noisy))
    data_out = data_out.assign({'cov_std': (('az','grg','sat'), cov_std)})

    return data_out

def resample_l1(data,osr):
    grg             = data.grg.to_numpy()
    az              = data.az.to_numpy()
    d_grg_new       = (grg[1] - grg[0]) / osr
    d_az_new        = (az[1] - az[0]) / osr
    
    data_resampled  = data.to_numpy()
    data_resampled  = zoom(data.values, (osr,osr,1,1), order=1)

    az_new  = np.linspace(az.min(), az.max(), data_resampled.shape[0]) # type: ignore
    grg_new = np.linspace(grg.min(), grg.max(), data_resampled.shape[1]) # type: ignore

    da_resampled    = data.interp(grg=grg_new, az=az_new, method="linear", kwargs={"fill_value": "extrapolate"})
    da_resampled[:] = data_resampled
    
    # # This is a sin
    # if key == 'nrcs':
    #     data_resampled_ds = data_resampled_ds.assign(
    #         nrcs=(["az", "grg", "sat", "pol"], data_resampled)
    #     )
    # elif key == 'dop':
    #     data_resampled_ds = data_resampled_ds.assign(
    #         dop=(["az", "grg", "sat", "pol"], data_resampled)
    #     )
    # elif key == 'imacs':
    #     data_resampled_ds = data_resampled_ds.assign(
    #         imacs=(["az", "grg", "sat", "pol"], data_resampled)
    #     )
    # elif key == 'rmacs':
    #     data_resampled_ds = data_resampled_ds.assign(
    #         rmacs=(["az", "grg", "sat", "pol"], data_resampled)
    #     )
    # elif key == 'cut_off':
    #     data_resampled_ds = data_resampled_ds.assign(
    #         cut_off=(["az", "grg", "sat", "pol"], data_resampled)
    #     )

    da_resampled = da_resampled.assign_attrs(
        resolution=(az[1] - az[0]), resolution_units="m", posting=d_az_new, posting_units="m"
    )
    return da_resampled, d_grg_new, d_az_new

