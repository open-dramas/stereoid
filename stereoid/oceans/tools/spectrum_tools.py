import logging
from collections import namedtuple
from typing import Tuple, Optional

import numpy
import numpy.typing as npt
import stereoid.oceans.waves.wave_spectra as swave_spectra
import stereoid.oceans.waves.spectral_conversions as spectral_conv
import stereoid.oceans.waves.high_resolution_var as hr_var
import stereoid.utils.tools as tools
from stereoid.oceans.forward_models import SAR_spectra as SAR_model

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoPair = namedtuple("ObsGeoPair", ["concordia", "discordia"])


def wave_number_grids(lambda_min: float, lambda_max: float, n_k: int) -> dict:
    """Wavelengths and wave number on grids"""
    g = 9.81
    k_min = 2 * numpy.pi / lambda_max  # minimum wave number
    k_max = 2 * numpy.pi / lambda_min  # should at least pass the Bragg wave
    # number
    # k_x = k_min * np.arange(1, n_k + 1)
    # vector of wave numbers (single side)
    k_x = numpy.reshape(
        10 ** numpy.linspace(numpy.log10(k_min), numpy.log10(k_max), n_k), (1, n_k)
    )
    # extend domain (distance increase higher wave noms)
    # k_x[ 20: ] = k_x[ 20: ] * 1.015 ** np.arange(2, n_k - 20)
    # double sided spectrum
    k_x = numpy.append(numpy.append(-numpy.flip(k_x), 0), k_x)
    dk = numpy.gradient(k_x, 1)
    # two-dimensionnal
    k_x = numpy.dot(numpy.ones((n_k * 2 + 1, 1)), k_x.reshape(1, n_k * 2 + 1))
    k_y = numpy.transpose(k_x)
    k = numpy.sqrt(k_x**2 + k_y**2)
    omega = numpy.where(k > 0, numpy.sqrt(g * k), 0)
    # 0 is cross-track direction waves, 90 along-trac
    phi = numpy.arctan2(k_y, k_x)
    # patch size matrix, Compute the outer product of two vectors.
    dks = numpy.outer(dk, dk)
    return {"k_x": k_x, "k_y": k_y, "k": k, "omega": omega, "phi": phi, "dks": dks}


def wave_number_grids_sar(numberofk: int, lambda_max: float) -> dict:
    # wave numbers for SAR spectra
    # wave numbers in a Cartesian grids (kx=cross,ky=along)
    g = 9.81
    Nk = numberofk
    kx = numpy.ones((1, Nk))
    dk = 2 * numpy.pi / lambda_max  # fundamental frequency
    kx[0, 0: int(Nk / 2)] = dk * numpy.arange(0, Nk / 2)
    kx[0, int(Nk / 2):] = dk * numpy.arange(-Nk / 2, 0)
    kx = numpy.dot(numpy.ones((Nk, 1)), kx)
    ky = numpy.transpose(kx)
    k = numpy.sqrt(kx**2 + ky**2)
    omega = numpy.sqrt(g * k)  # angular velocity
    phi = numpy.arctan2(ky, kx)
    # 0 is cross-track direction waves, 90 along-track
    dks = dk * dk * numpy.ones(kx.shape)
    return {"k_x": kx, "k_y": ky, "k": k, "omega": omega, "phi": phi, "dks": dks}


def make_SAR_spectra(
    numberofk: int,
    lambda_max: float,
    ws,
    model_shp: numpy.ndarray,
    obs_geo_pair: ObsGeoPair,
    along_track_sep: float,
    spec_samp: int,
    swell: Optional[bool] = False,
    progress_bar: Optional[bool] = True,
) -> tuple[npt.ArrayLike]:
    # override (maybe not necessary, check this)
    # obs_geo.set_swath(
    # incm, np.arange(tsc.shape[1]).reshape((1, tsc.shape[1])) * grid_spacing
    # )
    mshp = model_shp / spec_samp
    # compute one SAR spectrum per [spec_samp] km x [spec_samp] km
    dw = wave_number_grids_sar(numberofk, lambda_max)
    kshp = dw["k"].shape
    pg = progress_bar
    S_SAR_M = numpy.zeros((int(mshp[0]), int(mshp[1]), kshp[0], kshp[1]))
    S_SAR_F = numpy.zeros((int(mshp[0]), int(mshp[1]), kshp[0], kshp[1]))
    S_SAR_B = numpy.zeros((int(mshp[0]), int(mshp[1]), kshp[0], kshp[1]))
    ws_dir = 90 - (ws.dir - 180)
    # unpack the obs_geo instances
    obs_geo_concordia, obs_geo_discordia = (
        obs_geo_pair.concordia,
        obs_geo_pair.discordia,
    )
    for i in tools.progress(0, model_shp[0], step=spec_samp, progress_bar=pg):
        for j in range(0, model_shp[1], spec_samp):

            # get long-wave spectrum
            E = ws.efth[0, j + i * mshp[1], :, :]
            E = numpy.array(E.values)
            S = spectral_conv.SWAN2Cartesian(
                E, ws.freq.values, ws_dir.values, dw["k_x"], dw["k_y"], dw["dks"]
            )
            S[0, 0] = 0

            if swell == 1:
                logger.info("Warning swell not added to wave spectrum!")

            # scaling to work with Fourier transforms
            S = S * dw["dks"] * dw["dks"] * numberofk * numberofk

            # observations geometry (can be approximated with a flat-Earth)
            # TODO: tx and rx range are actually correctly calculated in
            # BistaticRadarGeometry (drama). PLD will update it to provide
            # interpolators as for other variables.
            # AT: REVIEW
            # index here so that we don't have to keep indexing later
            (
                obs_geo_c_angles_j,
                obs_geo_d_angles_j,
            ) = obs_geo_pair.concordia.get_angles_at_index(
                [0, j]
            ), obs_geo_pair.discordia.get_angles_at_index(
                [0, j]
            )
            Rt_c = obs_geo_concordia.swth_geo.inc2r_t(obs_geo_c_angles_j.inc_m)
            # indices for SAR spectra
            ii = int(i / spec_samp)
            jj = int(j / spec_samp)

            # compute spectra
            _sar_spec = SAR_model.make_SAR_spec_bist
            # Monostatic (note that R_t equals R_r)
            S_SAR_M[ii, jj, :, :] = _sar_spec(
                S,
                dw["k_x"],
                dw["k_y"],
                theta_t=obs_geo_c_angles_j.inc_m,
                theta_r=obs_geo_c_angles_j.inc_m,
                R_t=Rt_c,
                R_r=Rt_c,
                alpha=0,
            )
            S_SAR_M[ii, jj, 0, 0] = 0
            # Heading bistatic
            # AT: REVIEW concordia range
            Rr_c = obs_geo_concordia.swth_geo.inc2r_r(obs_geo_c_angles_j.inc_m)
            S_SAR_F[ii, jj, :, :] = _sar_spec(
                S,
                dw["k_x"],
                dw["k_y"],
                theta_t=obs_geo_c_angles_j.inc_m,
                theta_r=obs_geo_c_angles_j.inc_b,
                R_t=Rt_c,
                R_r=Rr_c,
                alpha=obs_geo_c_angles_j.bist_ang,
            )
            S_SAR_F[ii, jj, 0, 0] = 0
            # Trailing bistatic
            # TODO: here we need to use second instance of ObsGeo
            # AT: REVIEW
            Rt_d = obs_geo_discordia.swth_geo.inc2r_t(obs_geo_d_angles_j.inc_m)
            Rr_d = obs_geo_discordia.swth_geo.inc2r_r(obs_geo_d_angles_j.inc_m)
            S_SAR_B[ii, jj, :, :] = _sar_spec(
                S,
                dw["k_x"],
                dw["k_y"],
                theta_t=obs_geo_d_angles_j.inc_m,
                theta_r=obs_geo_d_angles_j.inc_b,
                R_t=Rt_d,
                R_r=Rr_d,
                alpha=obs_geo_d_angles_j.bist_ang,
            )
            S_SAR_B[ii, jj, 0, 0] = 0
    return S_SAR_M, S_SAR_F, S_SAR_B


def spectrum_short_waves_swan(
    model: dict,
    lambda_min: float,
    lambda_max: float,
    n_k: int,
    fetch: Optional[float] = 100e3,
) -> Tuple[dict, dict]:
    """Get reference spectrum from SWAN or other implemented model"""
    # neq_spec = 'SWAN'

    # mean wind direction
    # scene size cannot be too big
    wave_number = wave_number_grids(lambda_min, lambda_max, n_k)
    phi_w = (numpy.mean(numpy.arctan2(model["wnd_v"], model["wnd_u"])))

    wave_number["phi_w"] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    U_mean = numpy.nanmean(model["wnd_norm"])
    Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec(
        wave_number["k_x"], wave_number["k_y"], U_mean, fetch, phi_w, wave_number["dks"]
    )
    Sm = numpy.where(wave_number["k"] > 0, Bm * wave_number["k"] ** -4, 0)
    # Nm = numpy.where(wave_number['k'] > 0,
    #                  wave_number['omega'] / wave_number['k'] * Bm, 0)

    # significant wave height
    # Hs = 4 * numpy.sqrt(numpy.sum(Sm * wave_number['dks']))

    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
        Sm, wave_number["k_x"], wave_number["k_y"], U_mean, fetch, m_star=0.9
    )

    # This wind modulation transfer function should be applied to the
    # curvature spectrum 'Bm'
    Tw = hr_var.Johannessen2005_wind(
        wave_number["k_x"], wave_number["k_y"], U_mean, numpy.degrees(phi_w), m_star=0.9
    )
    mod_transfer = {"ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw}
    return mod_transfer, wave_number
