import logging
from collections import namedtuple
from typing import Tuple, Optional

import numpy
import stereoid.oceans.waves.wave_spectra as swave_spectra
import stereoid.oceans.waves.spectral_conversions as spectral_conv
import stereoid.utils.tools as tools
import stereoid.oceans.forward_models.wrappers as wrappers
from stereoid.oceans import ObsGeoAngles, RadarModel
from stereoid.polarimetry import pol_rotations as polrot
import stereoid.oceans.tools.observation_tools as obs_tools

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoTrio = namedtuple("ObsGeoTrio", ["concordia", "discordia", "sentinel1"])


def backscatter_doppler(
    ws,
    model: dict,
    obs_geo_trio: ObsGeoTrio,
    mod_transfer: dict,
    wn: dict,
    pol: Optional[str] = "V",
    rxpol: Optional[str] = "mM",
    swell: Optional[bool] = False,
    spec_type: Optional[str] = "SWAN",
    progress_bar: Optional[bool] = True,
    fetch: Optional[float] = 100e3,
    f0: Optional[float] = 5.4e9,
):
    """Polarimetric bistatic backscatter and Doppler
    ws: Wave spectra object from SWAN
    Model data: tsc, wnd, sst, anomalies,
    obs_geo:
    mod_transfer: Modulation transfer function
    """
    # TODO: also this needs to be refactored, California should not be
    # in name of file, also wrappers is questionable probably the wrappers
    # should go to the forward_models directory, as they are part of the
    # RIM
    # AT: REVIEW (moved to oceans.forward_models.wrappers)

    # polarimetry for rotations
    # pol='V'
    SHP = model["wnd_norm"].shape
    if rxpol == 'mM':
        polbase = ['m', 'M']
    elif rxpol == 'IO':
        polbase = ['I', 'O']
    else:
        logger.info("Unknown rxpol, defaulting to mM")
        rxpol = 'mM'
        polbase = ['m', 'M']
    # monostatic
    nrcs_mono, dop_mono, q = wrappers.make_grids_mono(SHP)

    # bistatic (heading)
    nrcs_me1, dop_me1, qb1 = wrappers.make_grids_bistatic(SHP)
    # Products as specified in Product Specification Document. xarrays would be better
    nrcsd = {"S1": {}, "HA": {}, "HB": {}}
    dopd = {"S1": {}, "HA": {}, "HB": {}}
    geom = {"S1": {}, "HA": {}, "HB": {}}
    covd = {
        "S1": numpy.zeros(SHP, dtype=complex),
        "HA": numpy.zeros(SHP, dtype=complex),
        "HB": numpy.zeros(SHP, dtype=complex),
    }
    for key in nrcsd.keys():
        geom[key] = {"incidence": numpy.zeros((SHP[0])), "other": numpy.zeros((SHP[0]))}
        if key == "S1":
            # Here for now I chose to use H/V for S1, but we could also just stay with I (=H) and O (=V)
            nrcsd[key] = {"H": numpy.zeros(SHP), "V": numpy.zeros(SHP)}
            dopd[key] = {"H": numpy.zeros(SHP), "V": numpy.zeros(SHP)}
        else:
            nrcsd[key] = {polbase[0]: numpy.zeros(SHP), polbase[1]: numpy.zeros(SHP)}
            dopd[key] = {polbase[0]: numpy.zeros(SHP), polbase[1]: numpy.zeros(SHP)}
    # cov_bi1 = np.zeros(SHP + (2,2))
    # cov_bi2 = np.zeros(SHP + (2,2))
    # cov_mono = np.zeros(SHP + (2,))
    # bistatic (trailing)
    nrcs_me2, dop_me2, qb2 = wrappers.make_grids_bistatic(SHP)

    # Change referentiel for direction of waves from SWAN:
    nwnd_mean = numpy.mean(model["wnd_norm"])
    wnd_dir_mean = numpy.mean(numpy.deg2rad( model[ "wnd_dir" ] ))
    if spec_type == "SWAN_noneq":
        logger.info(
            "Non_equilibrium spectrum from SWAN \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "Transfer functions to alter short waves by currents"
        )
    if spec_type == "Elf_noneq":
        logger.info(
            "Non-equilibrium spectrum from Elfouhaily \n"
            "Non-local wind used for Kudryavtsev spectrum \n"
            "Transfer functions to alter short waves by currents and wind anomalies"
        )
    if spec_type == "LUT":
        logger.info(
            "Non_equilibrium spectrum from Elfouhaily \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "No transfer functions"
        )
    (obs_geo_concordia, obs_geo_discordia) = (
        obs_geo_trio.concordia,
        obs_geo_trio.discordia,
    )
    inc_out = numpy.zeros((SHP[1]))
    # loop over all pixels
    # goes over each column (x-direction)
    k0 = numpy.pi * 2 * f0 / 3e8
    for j in tools.progress(0, SHP[1], step=1, progress_bar=progress_bar):
        if numpy.mod(j, 10) == 0:
            logger.debug(f"line {j:04d} / {SHP[1]}")

        # we use the griddata interpolator to rotate the spectrum
        # in azimuth this is always the same, so we can use the same indices

        # TODO: maybe check if we should use exact angle of monostatic equivalent
        # instead of half-bistatic angle approximation
        # AT: REVIEW calculate the bistatic angle from the equivalent monostatic
        # index here so we don't have to keep indexing later
        (
            obs_geo_c_angles_j,
            obs_geo_d_angles_j,
        ) = obs_geo_trio.concordia.get_angles_at_index(
            [0, j]
        ), obs_geo_trio.discordia.get_angles_at_index(
            [0, j]
        )
        inc_tx = obs_geo_c_angles_j.inc_m
        print(numpy.rad2deg(inc_tx))
        #if numpy.isnan(obs_geo_c_angles_j): sys.exit(1)
        #if numpy.isnan(obs_geo_d_angles_j): sys.exit(1)
        # print("Tx inc: %f" % numpy.degrees(inc_tx))
        inc_me = obs_geo_concordia.swth_geo.inc2me_inc(
            inc_tx
        )  # Here I am assuming that it is all radians
        # print("ME inc: %f" % numpy.degrees(inc_me))
        bistatic_angle_me = obs_geo_concordia.swth_geo.inc2bistatic_angle_az(inc_tx) / 2
        obs_geo_me_angles = ObsGeoAngles(inc_me, None, bistatic_angle_me)
        kx_h = wn["k_x"] * numpy.cos(bistatic_angle_me) - wn["k_y"] * numpy.sin(
            bistatic_angle_me
        )
        ky_h = wn["k_y"] * numpy.cos(bistatic_angle_me) + wn["k_x"] * numpy.sin(
            bistatic_angle_me
        )
        xy = numpy.column_stack((wn["k_x"].flatten(), wn["k_y"].flatten()))
        uv = numpy.column_stack((kx_h.flatten(), ky_h.flatten()))
        vtx_h, wts_h = wrappers.interp_weights(xy, uv)
        kr_c = 2 * k0 * obs_geo_concordia.swth_geo.inc2me_k_scaling(inc_tx)
        inc_me_d = obs_geo_discordia.swth_geo.inc2me_inc(inc_tx)
        bistatic_angle_me_d = (
            obs_geo_discordia.swth_geo.inc2bistatic_angle_az(inc_tx) / 2
        )
        obs_geo_me_angles_d = ObsGeoAngles(inc_me_d, None, bistatic_angle_me_d)
        kx_t = wn["k_x"] * numpy.cos(bistatic_angle_me_d) - wn["k_y"] * numpy.sin(
            bistatic_angle_me_d
        )
        ky_t = wn["k_y"] * numpy.cos(bistatic_angle_me_d) + wn["k_x"] * numpy.sin(
            bistatic_angle_me_d
        )
        xy = numpy.column_stack((wn["k_x"].flatten(), wn["k_y"].flatten()))
        uv = numpy.column_stack((kx_t.flatten(), ky_t.flatten()))
        vtx_t, wts_t = wrappers.interp_weights(xy, uv)
        kr_d = 2 * k0 * obs_geo_discordia.swth_geo.inc2me_k_scaling(inc_tx)

        # make a reference equilibrium spectrum, which will be modulated later
        if neq_spec != 'SWAN':
            nwnd_mean = numpy.mean( model[ "wnd_norm" ] )
            dwnd_mean = numpy.mean( wn[ "phi_w" ] )
            Bm, B_neq, B_eq, I_swpc = Kudry(
                wn[ "k_x" ], wn[ "k_y" ], nwnd_mean, 0, wn[ "phi_w" ], wn[ "dks" ] )

        for i in range(0, SHP[0]):  # goes over each row (y-direction)
            # long-wave spectrum
            # I think this should work, but be careful
            # TO DO check
            if ws is None:
                S_lw = 0
            else:
                ws_dir = 90 - (ws.dir - 180)
                E = ws.efth[0, j + i * SHP[1], :, :]
                E = numpy.array(E.values)
                S_lw = spectral_conv.SWAN2Cartesian(
                    E, ws.freq.values, ws_dir.values, wn["k_x"], wn["k_y"], wn["dks"]
                )
            B_lw = wn["k"] ** 4 * S_lw
            # Local wind
            nwnd_local = model["wnd_norm"][i, j]
            wnd_dir = numpy.deg2rad( model[ "wnd_dir" ][ i, j ] )
            if swell is True:
                logger.info("Warning swell currently not added to wave " "spectrum!")

            # short-wave spectrum
            if spec_type == "SWAN_noneq":
                wnd_dir = wn["phi_w"]
                Kudry = swave_spectra.Kudry_spec

                # here we create a local short-wave spectrum which is not altered by currents
                # it requies local wind speed and direction
                # the non-equilibrium part for the energy balance comes from SWAN's long waves
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn["k_x"], wn["k_y"], nwnd_local, 0, wnd_dir, wn["dks"], S=S_lw
                )

                # the effects of currents on the short waves are captured using transfer functions
                # the transfer functions do not consider relaxation, so only apply this to short waves
                Nm = numpy.where(wn["k"] > 0, wn["omega"] / wn["k"] * Bm, 0)
                dN = (
                    mod_transfer["ux"] * model["dudx"][i, j]
                    + mod_transfer["vx"] * model["dvdx"][i, j]
                    + mod_transfer["uy"] * model["dudy"][i, j]
                    + mod_transfer["vy"] * model["dvdy"][i, j]
                )
                # wave action after current
                N = Nm + dN
                # curvature after current
                B_sw = N / wn["omega"] * wn["k"]


                # the long waves of SWAN are merged with the short waves
                I_kp = numpy.argmax( S_lw )
                k_p = numpy.sqrt(
                    wn[ "k_x" ].ravel()[ I_kp ] ** 2 + wn[ "k_y" ].ravel()[ I_kp ] ** 2
                )
                B = swave_spectra.merge_spectra( B_lw, B_sw, wn[ "k_x" ], wn[ "k_y" ], 10 * k_p )

            elif spec_type == 'Elf_noneq':
                wnd_anomaly = model["wnd_anomaly"][i, j]
                wnd_transfer = mod_transfer["wnd"]

                # this creates a mean Kudry spectrum using non-local wind speed and direction
                # the non-equilibrium part of the spectrum comes from a mean Elfouhaily spectrum
                # this should be altered by wind and current transfer functions
                Kudry = swave_spectra.Kudry_spec
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn[ "k_x" ], wn[ "k_y" ], nwnd_mean, fetch, wnd_dir_mean, wn[ "dks" ] )

                # the effects of currents and wind anomalies on the short waves are captured using transfer functions
                # the transfer functions do not consider relaxation, so only apply this to short waves
                Nm = numpy.where( wn[ "k" ] > 0, wn[ "omega" ] / wn[ "k" ] * Bm, 0 )
                dN = (
                        mod_transfer[ "ux" ] * model[ "dudx" ][ i, j ]
                        + mod_transfer[ "vx" ] * model[ "dvdx" ][ i, j ]
                        + mod_transfer[ "uy" ] * model[ "dudy" ][ i, j ]
                        + mod_transfer[ "vy" ] * model[ "dvdy" ][ i, j ]
                )
                # alternations from the wind
                # this is a strange, because it has no direction, but it appears to work (Kudry2005)
                dB = wnd_transfer * wnd_anomaly / nwnd_mean * Bm
                N = Nm + dN  # wave action after current
                # curvature after current + wind
                B_sw = N / wn[ "omega" ] * wn[ "k" ] + dB

                # the long waves of SWAN are merged with the short waves
                I_kp = numpy.argmax( S_lw )
                k_p = numpy.sqrt(
                    wn[ "k_x" ].ravel()[ I_kp ] ** 2 + wn[ "k_y" ].ravel()[ I_kp ] ** 2
                )
                B = swave_spectra.merge_spectra( B_lw, B_sw, wn[ "k_x" ], wn[ "k_y" ], 10 * k_p )
            else:
                # this creates a Kudry spectrum using LUT wind speed, direction and fetch
                # the non-equilibrium part of the spectrum comes from an Elfouhaily spectrum
                Kudry = swave_spectra.Kudry_spec
                Bm, B_neq, B_eq, I_swpc = Kudry(wn[ "k_x" ], wn[ "k_y" ], nwnd_local, fetch, wnd_dir, wn[ "dks" ] )
                B = Bm * 1.0

            S = numpy.where(B > 0, wn["k"] ** -4 * B, 0)

            # - monostatic - #
            # call the monostatic wrapper
            bkscatt = wrappers.backscatter_Doppler_mono
            ij_smono, ij_dmono, qij = bkscatt(
                S,
                wn["k_x"],
                wn["k_y"],
                wn["dks"],
                #wn["phi_w"],
                wnd_dir,
                obs_geo_c_angles_j,
                nwnd_mean,
                fetch,
                degrees=False,
                u10_local=nwnd_local,
            )
            for key in nrcs_mono.keys():
                nrcs_mono[key][i, j] = ij_smono[key]
                dop_mono[key][i, j] = ij_dmono[key]
            q[i, j] = qij
            # - bistatic heading - #
            # rotate the spectrum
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
                #wn["phi_w"]
                wnd_dir + bistatic_angle_me,
                obs_geo_me_angles,
                obs_geo_c_angles_j,
                nwnd_mean,
                fetch,
                pol,
                degrees=False,
                k_r=kr_c,
                u10_local=nwnd_local,
            )
            for key in nrcs_me1.keys():
                nrcs_me1[key][i, j] = ij_sbi[key]
            for key in dop_me1.keys():
                dop_me1[key][i, j] = ij_dbi[key]

            # - bistatic trailing - #
            # rotate the spectrum
            Sb = wrappers.interpolate(S.flatten(), vtx_t, wts_t)
            Sb = Sb.reshape(wn["k"].shape)

            # call the bistatic wrapper (simply flip the bistatic angle with
            # respect to the heading satellite)
            ij_sbi, ij_dbi = bkscatt(
                Sb,
                wn["k_x"],
                wn["k_y"],
                wn["dks"],
                #wn["phi_w"]
                wnd_dir + bistatic_angle_me_d,
                obs_geo_me_angles_d,
                obs_geo_d_angles_j,
                nwnd_mean,
                fetch,
                pol,
                degrees=False,
                k_r=kr_d,
                u10_local=nwnd_local,
            )

            for key in nrcs_me2.keys():
                nrcs_me2[key][i, j] = ij_sbi[key]
            for key in dop_me2.keys():
                dop_me2[key][i, j] = ij_dbi[key]
        # Here I have a fixe geometry, i.e. all point are at the same range
        # LIST_BI =['Bragg', 'specular', 'wave_breaking', 'Bragg_cross',
        #          'specular_cross', 'wave_breaking_cross']
        # 1st satellite
        sigma_r = nrcs_me1["Bragg"][:, j]
        sigma_s = nrcs_me1["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]
        sigma_cp = nrcs_me1["wave_breaking_cross"][:, j]
        cov_bi1 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_concordia.swth_geo,
            txpol=pol,
            rxpol=rxpol,
            method="fp",
        )
        # PLD: we compute a phasor with the amplitude set by the corresponding NRCS
        # and a small phase proportional to the Doppler velocity of the component
        # The factor 100 is arbitrary, but it should be fine
        wdop_r_MM = sigma_r * numpy.exp(1j * dop_me1["Bragg_vv"][:, j] / 100)
        # print("%f" % numpy.angle(wdop_r_MM[0]))
        wdop_r_mm = sigma_r * numpy.exp(1j * dop_me1["Bragg_hh"][:, j] / 100)
        wdop_s = nrcs_me1["specular"][:, j] * numpy.exp(
            1j * dop_me1["specular"][:, j] / 100
        ) + nrcs_me1["wave_breaking"][:, j] * numpy.exp(
            1j * dop_me1["wave_breaking"][:, j] / 100
        )
        wdop_cp = nrcs_me1["wave_breaking_cross"][:, j] * numpy.exp(
            1j * dop_me1["wave_breaking_cross"][:, j] / 100
        )
        xcov_bi1 = polrot.monoeq2bistatic(
            wdop_r_MM,
            wdop_s,
            wdop_cp,
            inc_tx,
            obs_geo_concordia.swth_geo,
            sigma_hh_r=wdop_r_mm,  # PLD: This should work, buit it is evil.
            txpol=pol,
            rxpol=rxpol,
            method="fp",
        )
        nrcsd["HA"][polbase[0]][:, j] = cov_bi1[:, 0, 0]
        nrcsd["HA"][polbase[1]][:, j] = cov_bi1[:, 1, 1]
        dopd["HA"][polbase[0]][:, j] = (
            numpy.angle(xcov_bi1[:, 0, 0])
            * 100
            * kr_c
            / 2
            / numpy.pi
            * numpy.sin(inc_me)
        )
        dopd["HA"][polbase[1]][:, j] = (
            numpy.angle(xcov_bi1[:, 1, 1])
            * 100
            * kr_c
            / 2
            / numpy.pi
            * numpy.sin(inc_me)
        )
        covd["HA"][:, j] = cov_bi1[:, 0, 1]
        sigma_r = nrcs_me2["Bragg"][:, j]
        sigma_s = nrcs_me2["specular"][:, j] + nrcs_me1["wave_breaking"][:, j]
        sigma_cp = nrcs_me2["wave_breaking_cross"][:, j]
        # cov_bi2[:, j, : ,:]
        cov_bi2 = polrot.monoeq2bistatic(
            sigma_r,
            sigma_s,
            sigma_cp,
            inc_tx,
            obs_geo_discordia.swth_geo,
            txpol=pol,
            rxpol=rxpol,
            method="fp",
        )
        wdop_r_MM = sigma_r * numpy.exp(1j * dop_me2["Bragg_vv"][:, j] / 100)
        # print("%f" % numpy.angle(wdop_r_MM[0]))
        wdop_r_mm = sigma_r * numpy.exp(1j * dop_me2["Bragg_hh"][:, j] / 100)
        wdop_s = nrcs_me2["specular"][:, j] * numpy.exp(
            1j * dop_me2["specular"][:, j] / 100
        ) + nrcs_me2["wave_breaking"][:, j] * numpy.exp(
            1j * dop_me2["wave_breaking"][:, j] / 100
        )
        wdop_cp = nrcs_me2["wave_breaking_cross"][:, j] * numpy.exp(
            1j * dop_me2["wave_breaking_cross"][:, j] / 100
        )
        xcov_bi2 = polrot.monoeq2bistatic(
            wdop_r_MM,
            wdop_s,
            wdop_cp,
            inc_tx,
            obs_geo_discordia.swth_geo,
            sigma_hh_r=wdop_r_mm,  # PLD: This should work, buit it is evil.
            txpol=pol,
            rxpol=rxpol,
            method="fp",

        )
        nrcsd["HB"][polbase[0]][:, j] = cov_bi2[:, 0, 0]
        nrcsd["HB"][polbase[1]][:, j] = cov_bi2[:, 1, 1]
        dopd["HB"][polbase[0]][:, j] = (
            numpy.angle(xcov_bi2[:, 0, 0])
            * 100
            * kr_d
            / 2
            / numpy.pi
            * numpy.sin(inc_me_d)
        )
        dopd["HB"][polbase[1]][:, j] = (
            numpy.angle(xcov_bi2[:, 1, 1])
            * 100
            * kr_d
            / 2
            / numpy.pi
            * numpy.sin(inc_me_d)
        )
        covd["HB"][:, j] = cov_bi2[:, 0, 1]
        inc_out[j] = inc_tx

    if pol == "V" or pol == "v":
        nrcsd["S1"]["H"] = nrcs_mono["wave_breaking_cross"] * q
        nrcsd["S1"]["V"] = (nrcs_mono["Bragg"] + nrcs_mono["specular"]* (1 - q) + nrcs_mono["wave_breaking"] * q)
        dopd["S1"]["H"] = (
            dop_mono["wave_breaking_cross"]
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
        dopd["S1"]["V"] = (
            (
                (dop_mono["Bragg"] + dop_mono["specular"])
                + dop_mono["wave_breaking"]
            )
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
    else:
        nrcsd["S1"]["V"] = nrcs_mono["wave_breaking_cross"] * q
        nrcsd["S1"]["H"] = (nrcs_mono["Bragg"] + nrcs_mono["specular"]) * (
            1 - q
        ) + nrcs_mono["wave_breaking"] * q
        dopd["S1"]["V"] = (
            dop_mono["wave_breaking_cross"]
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
        dopd["S1"]["H"] = (
            (
                (dop_mono["Bragg"] + dop_mono["specular"])
                + dop_mono["wave_breaking"]
            )
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
    nrcsd["S1"]["incidence"] = numpy.rad2deg(inc_out)
    # return cov_mono, dop_mono, q, cov_bi1, dop_bi1, cov_bi2, dop_bi2
    return nrcsd, covd, dopd, q


def get_Kudry_spect(wn: dict, nwnd_mean: float, fetch: float, theta: float,
                    wnd_anomaly: float, wnd_transfer: float):
    Kudry = swave_spectra.Kudry_spec

    Bm, B_neq, B_eq, I_swpc = Kudry(
        wn["k_x"], wn["k_y"], nwnd_mean, fetch, theta, wn["dks"])
    Nm = numpy.where(wn["k"] > 0, wn["omega"] / wn["k"] * Bm, 0)
    # alterations from the current to be impolemented
    dN = 0
    #dN = (
    #    mod_transfer["ux"] * model["dudx"][i, j]
    #    + mod_transfer["vx"] * model["dvdx"][i, j]
    #    + mod_transfer["uy"] * model["dudy"][i, j]
    #    + mod_transfer["vy"] * model["dvdy"][i, j]
    #)
    # alternations from the wind
    dB = wnd_transfer * wnd_anomaly / nwnd_mean * Bm
    N = Nm + dN  # wave action after current
    # curvature after current + wind
    B_sw = N / wn["omega"] * wn["k"] + dB
    return B_sw

# This one is no longer used, so we will go.
def sum_items(dic: dict, cross=False) -> numpy.ndarray:
    if cross is True:
        _res = sum(dic[item] for item in dic if "cross" in item)
    else:
        _res = sum(dic[item] for item in dic if "cross" not in item)
    return _res


def add_noise(
    nrcs: dict, dop: dict, dx: float, par, dic_geom: Optional[dict] = {}
) -> None:
    if "obs_geo" in dic_geom.keys():
        obs_geo = dic_geom["obs_geo"]
    else:
        # REVIEW recall that build_geometry returns two ObsGeos, one for each
        # companion but for now we are only using one for the noise
        obs_geo, _ = obs_tools.build_geometry(par.parfile, par.incident_angle,
                                              dau=par.dau)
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
    radarm = RadarModel(
        obs_geo,
        fstr_s1,
        fstr_dual,
        fstr_ati,
        az_res=par.az_res,
        prod_res=dx,
        b_ati=par.b_ati,
    )
    isv = {}
    nrcs_o, dop_o, isv_o = radarm.add_errors(nrcs, dop, isv)
    return nrcs_o, dop_o, isv_o, dic_geom
