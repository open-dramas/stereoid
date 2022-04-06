import os
import logging
import pickle
from collections import namedtuple
from typing import Optional

import numpy
import xarray as xr
import stereoid.oceans.read_scenario_California as read_scenario_California
import stereoid.oceans.tools.scene_tools as scene_tools
import stereoid.oceans.tools.spectrum_tools as spectrum_tools
import stereoid.oceans.tools.backscatter_doppler_tools as bkscatter_doppler
import stereoid.oceans.tools.observation_tools as obs_tools
import stereoid.oceans.tools.write_tools as write_tools

# Define logger level for debug purposes
logger = logging.getLogger(__name__)


def run_stereoid_fwd(par):
    logger.info("Build observation and geometry")
    # Observation geometry
    obs_geo = obs_tools.build_geometry(par.parfile, par.incident_angle,
                                       dau=par.dau)

    # Observation Performance
    fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)

    # Read model Data and SWAN spectra
    logger.info("Read model Data")
    sizeaz = par.sizeaz
    sizer = par.sizer
    _reader = read_scenario_California.read_scenario_California
    model, mean_model = scene_tools.read_scene(par.scn_file, (sizeaz, sizer),
                                               _reader)
    model_shape = model["sst"].shape
    if par.read_from_netcdf:
        swan_nc_file = scene_tools.construct_swan_filepath(
            par.swan_file, par.swan_dir, sizeaz, sizer
        )
        logger.info(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
        ws = xr.open_dataset(swan_nc_file)
    else:
        logger.info("Read SWAN spectra from SWAN ascii output.")
        ws = scene_tools.read_swan_spectra(par.swan_file, sizeaz, sizer)
    # adjust observation geometry to match the width of model's swath
    shp1 = model_shape[1]
    _spac = numpy.arange(shp1).reshape((1, shp1)) * model["dx"]
    # set_swath modifies the properties of obs_geo!
    obs_geo.concordia.set_swath(numpy.radians(par.incident_angle), _spac)
    obs_geo.discordia.set_swath(numpy.radians(par.incident_angle), _spac)

    # Spectrum for short waves
    logger.info("Spectrum for short waves")
    mod_transfer, wn = spectrum_tools.spectrum_short_waves_swan(
        model, par.lambda_min, par.lambda_max, par.n_k, fetch=par.fetch
    )


    # Polarimetric bistatics backscatter and Doppler
    logger.info("Polarimetrics backscatter and Doppler")
    _res = bkscatter_doppler.backscatter_doppler(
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
    # Co and cross backscatter and Doppler
    # TODO we will use the monoeq2bistatic function to create the covariance
    # matrices with the correct correlation between the polarizations
    # We will also have to think a bit how we treat the noise, which is now
    # implemented for the diagonal elements of the covariance but not for
    # the cross terms, where the expected value is zero but the variance isn't.
    # A bit of thinking and validation required.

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
        nrcsd_o, dopd_o, isv_o, dgeom = bkscatter_doppler.add_noise(
            nrcsd, dopd, model["dx"], par, dic_geom=dgeom
        )

        dic_final["nrcs"] = nrcsd_o
        dic_final["dop"] = dopd_o

    nfile = f"{par.obs_file}.pyo"
    with open(nfile, "wb") as pf:
        pickle.dump(dic_final, pf)


    # Polarimetric SAR cross-spectra backscatter and Doppler
    logger.info("Polarimetrics backscatter and Doppler")
    _specres=spectrum_tools.make_SAR_spectra(
        ws,
        model,
        par.SAR_spectra_lambda_max,
        mod_transfer,
        wn,
        obs_geo,
        par.spec_samp,
        par.SAR_spectra_looks,
    )

    #return _specres


if __name__ == '__main__':
    import numpy as np
    from matplotlib import pyplot as plt
    import stereoid.utils.tools as tools



def run_partition_swan(par, partition: bool):
    if partition:
        logger.debug('Partitioning the SWAN dataset.')
        sizeaz = par.sizeaz
        sizer = par.sizer
        ws = scene_tools.partition_swan_spectra(par.swan_file, par.swan_dir,
                                                sizeaz, sizer)
    else:
        import wavespectra
        logger.debug('Converting the entire SWAN dataset to netCDF.')
        ws = wavespectra.read_swan(par.swan_file, dirorder=True, as_site=True)
        out_file = scene_tools.construct_swan_filepath(par.swan_file,
                                                       par.swan_dir,
                                                       None, None)
        logger.debug(f'Saving output to netcdf at {out_file}')
        ws.to_netcdf(out_file)
        logger.info('Finished reading SWAN spectra')


def compute_lut(par):
    import multiprocessing
    from multiprocessing import Process
    THREADS = 10
    #pool = multiprocessing.Pool(THREADS)

    logger.info("Build observation and geometry")
    # Observation geometry
    obs_geo = obs_tools.build_geometry(par.parfile, par.incident_angle,
                                       dau=par.dau)

    # Observation Performance
    fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)

    # Specification for the case of the LUT:
    range_length = 250e3
    nb_points = 10
    ws = None
    list_key_param = ["lambda_min", "lambda_max", "n_k", "txpol", "rxpolbase",
                      "progress_bar", "obs_nonoise_file", "main_out"]
    from_param = {}
    for key in list_key_param:
        from_param[key] = getattr(par, key)
    # inverses wave age
    iwa = 1 / numpy.arange(0.1, 0.9, 0.1) # inverse wave age


    #_spac = numpy.arange(nb_points).reshape((1, nb_points)) * range_resolution
    _spac = numpy.linspace(0, range_length, num=nb_points).reshape((1, nb_points))
    # set_swath modifies the properties of obs_geo!
    obs_geo.concordia.set_swath(numpy.radians(par.incident_angle), _spac)
    obs_geo.discordia.set_swath(numpy.radians(par.incident_angle), _spac)
    procs = []
    jobs = []
    for _wnd_norm in range(5, 10, 2): #22, 2):
        for _iwa in iwa:
            job = (_wnd_norm, _iwa, nb_points, from_param, obs_geo)
            #jobs.append(job)
            #worker_lut(_wnd_norm, _iwa, nb_points, from_param, obs_geo)
            proc = Process(target=worker_lut, args=job)
            procs.append(proc)
            proc.start()
#    print(jobs[0], jobs[1])
#    pool.map(worker_lut, jobs)
#    pool.close()
    # complete the processes
    for proc in procs:
        proc.join()


def worker_lut(_wnd_norm: float,_iwa: float, nb_points: int,
               par: dict, obs_geo):
            # dimensionless fetch scalar
            X_0 = 22E3
            g = 9.81
            # compute fetch from iwa
            X = numpy.arctanh((_iwa / 0.84 ) ** (-1/0.75)) ** (1 / 0.4) * X_0
            k_0 = g / _wnd_norm ** 2
            fetch = X / k_0
            ws = None

            # model dict should contain wnd_u, wnd_v, wnd_norm, wnd_anomaly
            model = scene_tools.generate_wind(nb_points, _wnd_norm)
            # Spectrum for short waves
            logger.info("Spectrum for short waves")
            mod_transfer, wn = spectrum_tools.spectrum_short_waves_swan(
                model, par["lambda_min"], par["lambda_max"], par["n_k"], fetch=fetch
            )

            # Polarimetric bistatics backscatter and Doppler
            logger.info("Polarimetrics backscatter and Doppler")
            _res = bkscatter_doppler.backscatter_doppler(
                ws,
                model,
                obs_geo,
                mod_transfer,
                wn,
                pol=par["txpol"],
                neq_spec='',
                rxpol=par["rxpolbase"],
                progress_bar=par["progress_bar"],
                fetch=fetch,
            )
            # nrcs_mono, dop_mono, q, nrcs_bi1, dop_bi1, nrcs_bi2, dop_bi2 = _res
            nrcsd, covd, dopd, q = _res

            os.makedirs(par["main_out"], exist_ok=True)
            # Co and cross backscatter and Doppler
            # TODO we will use the monoeq2bistatic function to create the covariance
            # matrices with the correct correlation between the polarizations
            # We will also have to think a bit how we treat the noise, which is now
            # implemented for the diagonal elements of the covariance but not for
            # the cross terms, where the expected value is zero but the variance isn't.
            # A bit of thinking and validation required.

            dic_final = {"wn": wn, "model": model, "nrcs": nrcsd, "dop": dopd,
                         "cov": covd}
            print(fetch)
            iwn = int(_wnd_norm)
            fkm = int(fetch/1000)
            _obsf = par["obs_nonoise_file"]
            _pat = f"{_obsf}wind_{iwn:02d}_fetch_{fkm:03d}"
            nfile = f"{_pat}.pyo"
            with open(nfile, "wb") as pf:
                pickle.dump(dic_final, pf)
            nfile = f"{_pat}.nc"
            incidence = nrcsd["S1"]["incidence"]
            write_tools.save_lut(nfile, dic_final, fetch, incidence)

