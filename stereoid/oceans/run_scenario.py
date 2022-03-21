import os
import logging
import pickle
from collections import namedtuple
from typing import Tuple, Optional, Sequence

import numpy
import numpy.typing as npt
import scipy
import xarray as xr
import drama.constants as cnst
from drama.geo.bistatic_pol import CompanionPolarizations

# wavespectra is an optional package
try:
    import wavespectra
    has_wavespectra = True
except ModuleNotFoundError:
    has_pydap = False

import stereoid.sar_performance as sar_perf
import stereoid.oceans.waves.wave_spectra as swave_spectra
import stereoid.oceans.waves.spectral_conversions as spectral_conv
import stereoid.oceans.waves.high_resolution_var as hr_var
import stereoid.utils.tools as tools
import stereoid.oceans.read_scenario_California as read_scenario_California
import stereoid.oceans.forward_models.wrappers as wrappers
from stereoid.oceans import ObsGeoAngles, ObsGeo, RadarModel
from stereoid.oceans.forward_models import SAR_spectra as SAR_model
from stereoid.polarimetry import pol_rotations as polrot

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
ObsGeoPair = namedtuple("ObsGeoPair", ["concordia", "discordia"])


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

    # Observation geometry calculated from orbit
    obs_geo_concordia = ObsGeo.from_companion_polarizations(
        incident, cp_concordia, True
    )
    obs_geo_discordia = ObsGeo.from_companion_polarizations(
        incident, cp_discordia, True
    )
    return ObsGeoPair(obs_geo_concordia, obs_geo_discordia)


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


def read_scene(scn_file, size_cut, read_function):
    """Read california data and SWAN data
    Image size, let us arbitrarily do (20,20)
    For now set the rotation angle to zero, so that the input grids can be
    aligned properly
    Otherwise, make sure that you run SWAN on the according, rotated gridi
    as well
    """
    # TODO: we should refactor this, California cannot be hard coded as only option
    # AT: REVIEW
    tsc_all, wind_all, sst_all, dx = read_function(scn_file, smp_out=1e3, rot_angle=0)
    # Cut model:
    # ToDo: Handle irregular grid
    tsc, wind, sst, xs, ys = cut_scene(
        tsc_all, wind_all, sst_all, dx, size_cut[0], size_cut[1]
    )
    model = {
        "tsc_u": tsc[:, :, 0],
        "tsc_v": tsc[:, :, 1],
        "wnd_u": wind[:, :, 0],
        "wnd_v": wind[:, :, 1],
        "sst": sst,
    }
    model["wnd_norm"] = numpy.sqrt(model["wnd_u"] ** 2 + model["wnd_v"] ** 2)

    # Project current to estimate roughly interior currents:
    model["ic_u"], model["ic_v"] = project_deep_currents(model["tsc_u"], model["tsc_v"])
    model["dx"] = dx
    model["dy"] = dx
    # mean values
    mean_model = {}
    for key in model.keys():
        mean_model[key] = numpy.mean(model[key])

    # compute divergence of currents
    # TODO: recompute accurate divergence and gradient
    # Here dx = dy
    model["dudy"], model["dudx"] = numpy.gradient(model["tsc_u"], dx, dx)
    model["dvdy"], model["dvdx"] = numpy.gradient(model["tsc_v"], dx, dx)

    model["dicudy"], model["dicudx"] = numpy.gradient(model["ic_u"], dx, dx)
    model["dicvdy"], model["dicvdx"] = numpy.gradient(model["ic_v"], dx, dx)

    # compute SST  and wind norm anomalies
    for key in ("sst", "wnd_norm"):
        # variations should not be too big and scene size also not too large
        model[f"{key}_anomaly"] = model[key] - mean_model[key]
    return model, mean_model


def cut_scene(tsc_all, wind_all, sst_all, dx, sizeaz, sizer):
    """Cut scene from Ocean dynamics model to IWS range
    Input: Current, wind, sst, grid spacing in km
    Output: Cut current, wind, sst, size of domain in x and y
    """
    # Cut size to IWS range
    dy = dx * 1.0
    slicex = slice(int(sizeaz[0] / dy), int(sizeaz[1] / dy))
    slicey = slice(int(sizer[0] / dx), int(sizer[1] / dx))
    tsc = tsc_all[slicex, slicey, :]
    wind = wind_all[slicex, slicey, :]
    sst = sst_all[slicex, slicey]
    xs = dx * numpy.arange(tsc.shape[1])
    ys = dy * numpy.arange(tsc.shape[0])
    return tsc, wind, sst, xs, ys


def construct_swan_filepath(
    swan_path: str, swan_dir: str, sizeaz: Sequence = None, sizer: Sequence = None
) -> str:
    """
    Constructs the path to the SWAN netCDF file.

    The file name includes the boundaries of the azimuth and range coordinates
    if those are passed to the function as arguments. The file name constructed
    has the format:
    {swan_ascii_filename}_x_{min_range}_{max_range}_y_{min_azimuth}_{max_azimuth}

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate (Default Value is None).
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate (Default value is None).

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    input_file_name, _ = os.path.splitext(os.path.basename(swan_path))
    if (sizer is None) or (sizeaz is None):
        filename = os.path.join(swan_dir, input_file_name + ".nc")
    else:
        xmin, xmax = sizer
        ymin, ymax = sizeaz
        xy = f"x_{int(xmin // 1000):03}_{int(xmax // 1000):03}_y_{int(ymin // 1000):03}_{int(ymax // 1000):03}"
        filename = os.path.join(swan_dir, input_file_name + "_" + xy + ".nc")
    return filename


def partition_swan_spectra(
    swan_path: str, swan_dir: str, sizeaz: Sequence, sizer: Sequence
) -> str:
    """
    Reads the output of the SWAN model, partitions it into a smaller dataset and
    stores the result as netCDF.

    The output of swan can be large, in the order of GB. Partitioning it, and
    saving the smaller partitioned dataset into netCDF format can be useful as
    it allows the creation of smaller test cases.

    Parameters
    ----------
    swan_path : str
        The path to the SWAN ASCII file.
    swan_dir : str
        Path to the directory to store the output as a netCDF file.
    sizeaz : Sequence
        Sequence where the first element is the minimum azimuth coordinate and the
        second is the maximum azimuth coordinate.
    sizer : Sequence
        Sequence where the first element is the minimum range coordinate and the
        second is the maximum range coordinate.

    Returns
    -------
    str
        The path to the netCDF file where the partitioned dataset was saved.
    """
    if not has_wavespectra:
        logger.error(
            "Reading the output of SWAN in ASCII requires the wavespectra package"
        )
        raise ImportError
    logger.debug("Read swan dataset.")
    ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
    logger.debug("End read swan.")
    ymin, ymax = sizeaz
    xmin, xmax = sizer
    Iy = (ws.lat >= ymin) & (ws.lat < ymax)
    Ix = (ws.lon >= xmin) & (ws.lon < xmax)
    logger.debug("Partioning data.")
    ws = ws.where(Ix & Iy, drop=True)
    out_file = construct_swan_filepath(swan_path, swan_dir, sizeaz, sizer)
    logger.debug(f"Saving output to netcdf at {out_file}")
    ws.to_netcdf(out_file)
    return out_file


def read_swan_spectra(
    swan_path: str, sizeaz: list, sizer: list
):  # -> wavespectra.specdataset.SpecDataset:
    """Read the SWAN data and crop
    we read it in a one-dimensional way, because
    alpha=-obsgeo.bist_ang[0][j] wavespectra does weird
    things
    """
    if not has_wavespectra:
        logger.error(
            "Reading the output of SWAN in ASCII requires the wavespectra package"
        )
        raise ImportError
    logger.debug("read swan")
    ws = wavespectra.read_swan(swan_path, dirorder=True, as_site=True)
    logger.debug("end read swan")
    Iy = (ws.lat >= sizeaz[0]) & (ws.lat < sizeaz[1])
    Ix = (ws.lon >= sizer[0]) & (ws.lon < sizer[1])
    ws = ws.where(Ix & Iy, drop=True)
    return ws


def project_deep_currents(tsc_u, tsc_v):
    # currents at a bit of depth (I assume a ratio of 1/100 depth vs
    # horizontal scales)
    ic_u = numpy.zeros(tsc_u.shape)
    ic_v = numpy.zeros(tsc_v.shape)
    # interior currents
    ic_u = scipy.signal.convolve2d(tsc_u, numpy.ones((3, 3)) / 3 / 3, "same")
    ic_v = scipy.signal.convolve2d(tsc_v, numpy.ones((3, 3)) / 3 / 3, "same")
    return ic_u, ic_v


def wave_number_grids(lambda_min, lambda_max, n_k):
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


def wave_number_grids_sar(numberofk, lambda_max):
    # wave numbers for SAR spectra
    # wave numbers in a Cartesian grids (kx=cross,ky=along)
    g = 9.81
    Nk = numberofk
    kx = numpy.ones((1, Nk))
    dk = 2 * numpy.pi / lambda_max  # fundamental frequency
    kx[0, 0 : int(Nk / 2)] = dk * numpy.arange(0, Nk / 2)
    kx[0, int(Nk / 2) :] = dk * numpy.arange(-Nk / 2, 0)
    kx = numpy.dot(numpy.ones((Nk, 1)), kx)
    ky = numpy.transpose(kx)
    k = numpy.sqrt(kx**2 + ky**2)
    omega = numpy.sqrt(g * k)  # angular velocity
    phi = numpy.arctan2(ky, kx)
    # 0 is cross-track direction waves, 90 along-track
    dks = dk * dk * numpy.ones(kx.shape)
    return kx, ky, k, omega, phi, dks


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
    kx, ky, k, omega, phi, dks = wave_number_grids_sar(numberofk, lambda_max)
    kshp = k.shape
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
                E, ws.freq.values, ws_dir.values, kx, ky, dks
            )
            S[0, 0] = 0

            if swell == 1:
                logger.info("Warning swell not added to wave spectrum!")

            # scaling to work with Fourier transforms
            S = S * dks * dks * numberofk * numberofk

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
                kx,
                ky,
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
                kx,
                ky,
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
                kx,
                ky,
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
):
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


def backscatter_doppler(
    ws,
    model: dict,
    obs_geo_pair: ObsGeoPair,
    mod_transfer: dict,
    wn: dict,
    pol: Optional[str] = "V",
    rxpol: Optional[str] = "mM",
    swell: Optional[bool] = False,
    neq_spec: Optional[str] = "SWAN",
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
    SHP = model["sst"].shape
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
    covd = {
        "S1": numpy.zeros(SHP, dtype=complex),
        "HA": numpy.zeros(SHP, dtype=complex),
        "HB": numpy.zeros(SHP, dtype=complex),
    }
    for key in nrcsd.keys():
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
    ws_dir = 90 - (ws.dir - 180)
    nwnd_mean = numpy.mean(model["wnd_norm"])
    if neq_spec == "SWAN":
        logger.info(
            "Non_equilibrium spectrum from SWAN \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "Transfer functions to alter short-waves by currents"
        )
    (obs_geo_concordia, obs_geo_discordia) = (
        obs_geo_pair.concordia,
        obs_geo_pair.discordia,
    )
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
        ) = obs_geo_pair.concordia.get_angles_at_index(
            [0, j]
        ), obs_geo_pair.discordia.get_angles_at_index(
            [0, j]
        )
        inc_tx = obs_geo_c_angles_j.inc_m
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

        for i in range(0, SHP[0]):  # goes over each row (y-direction)
            # long-wave spectrum
            # I think this should work, but be careful
            # TO DO check
            E = ws.efth[0, j + i * SHP[1], :, :]
            E = numpy.array(E.values)
            S_lw = spectral_conv.SWAN2Cartesian(
                E, ws.freq.values, ws_dir.values, wn["k_x"], wn["k_y"], wn["dks"]
            )
            B_lw = wn["k"] ** 4 * S_lw
            # Local wind
            nwnd_local = model["wnd_norm"][i, j]
            if swell is True:
                logger.info("Warning swell currently not added to wave " "spectrum!")

            # short-wave spectrum
            if neq_spec == "SWAN":
                Kudry = swave_spectra.Kudry_spec
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn["k_x"], wn["k_y"], nwnd_mean, 0, wn["phi_w"], wn["dks"], S=S_lw
                )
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
            if neq_spec != "SWAN":
                if j == 0 and i == 0:
                    logger.info(
                        "Non_equilibrium from Elfouhaily \n"
                        "Non-local wind used for Kudryavtsev spectrum "
                        "\n"
                        "Transfer functions to alter short-waves by "
                        "currents and local wind \n"
                    )
                # alterations from the current
                dN = (
                    mod_transfer["ux"] * model["dudx"][i, j]
                    + mod_transfer["vx"] * model["dvdx"][i, j]
                    + mod_transfer["uy"] * model["dudy"][i, j]
                    + mod_transfer["vy"] * model["dvdy"][i, j]
                )
                # alternations from the wind
                dB = mod_transfer["wnd"] * model["wnd_anomaly"][i, j] / nwnd_mean * Bm
                N = Nm + dN  # wave action after current
                # curvature after current + wind
                B_sw = N / wn["omega"] * wn["k"] + dB

            # merge wave spectra
            I_kp = numpy.argmax(S_lw)
            k_p = numpy.sqrt(
                wn["k_x"].ravel()[I_kp] ** 2 + wn["k_y"].ravel()[I_kp] ** 2
            )
            B = swave_spectra.merge_spectra(B_lw, B_sw, wn["k_x"], wn["k_y"], 10 * k_p)
            S = numpy.where(B > 0, wn["k"] ** -4 * B, 0)

            # - monostatic - #
            # call the monostatic wrapper
            bkscatt = wrappers.backscatter_Doppler_mono
            ij_smono, ij_dmono, qij = bkscatt(
                S,
                wn["k_x"],
                wn["k_y"],
                wn["dks"],
                wn["phi_w"],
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
                wn["phi_w"] + bistatic_angle_me,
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
                wn["phi_w"] + bistatic_angle_me_d,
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
        #print("%f" % numpy.angle(wdop_r_MM[0]))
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
            sigma_hh_r = wdop_r_mm,  # PLD: This should work, buit it is evil.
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
        #print("%f" % numpy.angle(wdop_r_MM[0]))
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
            sigma_hh_r = wdop_r_mm,  # PLD: This should work, buit it is evil.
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


    if pol == "V" or pol == "v":
        nrcsd["S1"]["H"] = nrcs_mono["wave_breaking_cross"] * q
        nrcsd["S1"]["V"] = (nrcs_mono["Bragg"] + nrcs_mono["specular"][:, j]) * (
            1 - q
        ) + nrcs_mono["wave_breaking"][:, j] * q
        dopd["S1"]["H"] = (
            dop_mono["wave_breaking_cross"]
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
        dopd["S1"]["V"] = (
            (
                (dop_mono["Bragg"] + dop_mono["specular"][:, j])
                + dop_mono["wave_breaking"][:, j]
            )
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
    else:
        nrcsd["S1"]["V"] = nrcs_mono["wave_breaking_cross"] * q
        nrcsd["S1"]["H"] = (nrcs_mono["Bragg"] + nrcs_mono["specular"][:, j]) * (
            1 - q
        ) + nrcs_mono["wave_breaking"][:, j] * q
        dopd["S1"]["V"] = (
            dop_mono["wave_breaking_cross"]
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
        dopd["S1"]["H"] = (
            (
                (dop_mono["Bragg"] + dop_mono["specular"][:, j])
                + dop_mono["wave_breaking"][:, j]
            )
            * k0
            / numpy.pi
            * numpy.sin(obs_geo_concordia._inc_m)
        )
    # return cov_mono, dop_mono, q, cov_bi1, dop_bi1, cov_bi2, dop_bi2
    return nrcsd, covd, dopd, q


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
        obs_geo, _ = build_geometry(par.parfile, par.incident_angle, dau=par.dau)
        dic_geom["obs_geo"] = obs_geo
    if "frstr_dual" in dic_geom.keys():
        fstr_dual = dic_geom["fstr_dual"]
        fstr_ati = dic_geom["fstr_ati"]
        fstr_s1 = dic_geom["fstr_s1"]
    else:
        fstr_dual, fstr_ati, fstr_s1 = build_performance_file(par)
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


def run_stereoid_fwd(par):
    logger.info("Build observation and geometry")
    # Observation geometry
    obs_geo = build_geometry(par.parfile, par.incident_angle, dau=par.dau)

    # Observation Performance
    fstr_dual, fstr_ati, fstr_s1 = build_performance_file(par)

    # Read model Data and SWAN spectra
    logger.info("Read model Data")
    sizeaz = par.sizeaz
    sizer = par.sizer
    _reader = read_scenario_California.read_scenario_California
    model, mean_model = read_scene(par.scn_file, (sizeaz, sizer), _reader)
    model_shape = model["sst"].shape
    if par.read_from_netcdf:
        swan_nc_file = construct_swan_filepath(
            par.swan_file, par.swan_dir, sizeaz, sizer
        )
        logger.info(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
        ws = xr.open_dataset(swan_nc_file)
    else:
        logger.info("Read SWAN spectra from SWAN ascii output.")
        ws = read_swan_spectra(par.swan_file, sizeaz, sizer)
    # adjust observation geometry to match the width of model's swath
    shp1 = model_shape[1]
    _spac = numpy.arange(shp1).reshape((1, shp1)) * model["dx"]
    # set_swath modifies the properties of obs_geo!
    obs_geo.concordia.set_swath(numpy.radians(par.incident_angle), _spac)
    obs_geo.discordia.set_swath(numpy.radians(par.incident_angle), _spac)

    # Spectrum for short waves
    logger.info("Spectrum for short waves")
    mod_transfer, wn = spectrum_short_waves_swan(
        model, par.lambda_min, par.lambda_max, par.n_k, fetch=par.fetch
    )

    # Polarimetric bistatics backscatter and Doppler
    logger.info("Polarimetrics backscatter and Doppler")
    _res = backscatter_doppler(
        ws,
        model,
        obs_geo,
        mod_transfer,
        wn,
        pol=par.txpol,
        rxpol=par.rxpolbase,
        progress_bar=par.progress_bar,
        fetch=par.fetch,
    )
    # nrcs_mono, dop_mono, q, nrcs_bi1, dop_bi1, nrcs_bi2, dop_bi2 = _res
    nrcsd, covd, dopd, q = _res
    _tmpdic = {
        "nrcs": nrcsd,
        "dop": dopd,
        "cov": covd,
        "q": q,
        "wn": wn,
        "model": model,
    }
    nfile = f"{os.path.splitext(par.obs_file)[0]}_tmp.pyo"
    os.makedirs(par.main_out, exist_ok=True)
    with open(nfile, "wb") as pf:
        pickle.dump(_tmpdic, pf)
    # Co and cross backscatter and Doppler
    # TODO we will use the monoeq2bistatic function to create the covariance
    # matrices with the correct correlation between the polarizations
    # We will also have to think a bit how we treat the noise, which is now
    # implemented for the diagonal elements of the covariance but not for
    # the cross terms, where the expected value is zero but the variance isn't.
    # A bit of thinking and validation required.
    f0 = 5.4e9
    wl = cnst.c / f0
    # nrcs_co = {}
    # nrcs_co['mono'] = (nrcs_mono['Bragg'] + nrcs_mono['specular'] * (1 - q)
    #                    + q * nrcs_mono['wave_breaking'])
    # nrcs_co['bi1'] = sum_items(nrcs_bi1, cross=False)
    # nrcs_co['bi2'] = sum_items(nrcs_bi2, cross=False)
    # nrcs_cr = {}
    # nrcs_cr['mono'] = q * nrcs_mono['wave_breaking_cross']
    # nrcs_cr['bi1'] = sum_items(nrcs_bi1, cross=True)
    # nrcs_cr['bi2'] = sum_items(nrcs_bi2, cross=False)
    # dop_co = {}
    # _inc = numpy.deg2rad(obs_geo.concordia.inc_m[0])
    # dop_co['mono'] = (sum_items(dop_mono, cross=False) / wl * 2
    #                   * numpy.sin(_inc))
    # dop_co['bi1'] = sum_items(dop_bi1, cross=False) / wl * 2 * numpy.sin(_inc)
    # dop_co['bi2'] = sum_items(dop_bi2, cross=False) / wl * 2 * numpy.sin(_inc)
    # dop_cr = {}
    # dop_cr['mono'] = sum_items(dop_mono, cross=True) / wl * 2 * numpy.cos(_inc)
    # dop_cr['bi1'] = sum_items(dop_bi1, cross=True) / wl * 2 * numpy.cos(_inc)
    # dop_cr['bi2'] = sum_items(dop_bi2, cross=True) / wl * 2 * numpy.cos(_inc)
    #  ToDo: Add errors cf Radar model

    dic_final = {"wn": wn, "model": model, "nrcs": nrcsd, "dop": dopd, "cov": covd}
    nfile = f"{par.obs_nonoise_file}.pyo"
    with open(nfile, "wb") as pf:
        pickle.dump(dic_final, pf)
    if par.noise is True:
        # REVIEW I'm only passing one of the two ObsGeos. Should we consider
        # both geometries for the noise?
        dgeom = {
            "obs_geo": obs_geo.concordia,
            "fstr_dual": fstr_dual,
            "fstr_ati": fstr_ati,
            "fstr_s1": fstr_s1,
        }
        nrcsd_o, dopd_o, isv_o, dgeom = add_noise(
            nrcsd, dopd, model["dx"], par, dic_geom=dgeom
        )

        dic_final["nrcs"] = nrcsd_o
        dic_final["dop"] = dopd_o

    nfile = f"{par.obs_file}.pyo"
    with open(nfile, "wb") as pf:
        pickle.dump(dic_final, pf)
