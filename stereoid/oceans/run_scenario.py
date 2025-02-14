import os
import logging
import pickle

import numpy as np
import xarray as xr
from scipy.signal import convolve2d
from scipy.ndimage import median_filter
import drama.utils.resample as dr_resample
from drama.io import cfg as cfg
from datetime import datetime

from stereoid.oceans.forward_models.RIM_constants import constants as co
import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.read_scenario_California as read_scenario_California
import stereoid.oceans.scene_preparation.read_scenarios as read_scenarios
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.forward_models.spectrum_tools as spectrum_tools
import stereoid.oceans.forward_models.backscatter_doppler_tools as bkscatter_doppler
import stereoid.oceans.tools.observation_tools as obs_tools
import stereoid.oceans.io.write_tools as write_tools
import stereoid.oceans.io.read_tools as read_tools

WW3_VARIABLE_NAMES_MAP = {
    "time": "time",
    "frequency": "freq",
    "direction": "dir",
    "station": "site",
    "efth": "efth",
    "longitude": "lon",
    "latitude": "lat",
    "wnddir": "wdir",
    "wnd": "wspd",
}
WW3_VARIABLES_TO_KEEP = set(WW3_VARIABLE_NAMES_MAP.values())
# Define logger level for debug purposes
logger = logging.getLogger(__name__)
logging.getLogger('numba').setLevel(logging.WARNING)


def tolist(x):
    if isinstance(x, list):
        return x
    else:
        return [x]


def make_default(cfg):
    p.noise = cfg.run_options.noise
    p.progress_bar = getattr(p, 'progress_bar', True)
    p.nprocessor = getattr(p, 'nprocessor', 18)

    # Geometry
    p.dau = getattr(p, 'dau', 400E3)
    p.incident_angle = getattr(p, 'incident_angle', 31)

    # Mode for SAR
    p.parfile = getattr(p, 'parfile', 'Hrmny_2021_1.cfg')
    p.rx_ipc_name = getattr(p, 'rx_ipc_name', "tud_2020_tripple_ati")
    p.rx_cpc_name = getattr(p, 'rx_cpc_name', "tud_2020_tripple")
    # az_res_dct = {"WM": 5, "IWS": 20}
    # mode =
    # az_res = az_res_dct[mode]
    # b_ati = 9

    # Polarization
    p.txpol = getattr(p, 'txpol', 'V')
    p.rxpolbase = getattr(p, 'rxpolbase', 'mM')

    # Wave spectral parameters
    p.lambda_range = getattr(p, 'lambda_range', None)
    if p.lambda_range is None:
        p.lambda_min = getattr(p, 'lambda_min', None)
        p.lambda_max = getattr(p, 'lambda_max', None)
        p.n_k = getattr(p, 'n_k', None)
        p.lambda_range = (p.lambda_min, p.lambda_max, p.n_k)
    if None in p.lambda_range:
        p.lambda_range = getattr(p, 'lambda_range', (0.01, 1000, 200))
    p.lambda_min, p.lambda_max, p.n_k = p.lambda_range

    # SAR spectrum parameters
    p.SAR_spectra_lambda_max = getattr(p, "SAR_spectra_lambda_max", 2000)
    p.spec_samp = tolist(getattr(p, 'spec_samp', [10, 10]))
    if len(p.spec_samp) < 2:
        p.spec_samp = [p.spec_samp[0], p.spec_samp[0]]
    p.SAR_spectra_looks = getattr(p, "SAR_spectra_looks", 25)
    p.SAR_spectra_noise = getattr(p, "SAR_spectra_noise", True)

    # Output parameters
    p.main_out = getattr(p, 'main_out', './')
    p.obs_nonoise_file = getattr(p, 'obs_nonoise_file', 'default_harmony')
    p.obs_file = getattr(p, 'obs_file', 'default_harmony')
    # lvariable = ["Doppler", "Backscatter", "imacs", "cut_off"]
    lvariable = ["Doppler", "Backscatter"] # NOTE Changed Owen
    p.list_variable = getattr(p, 'list_variable', lvariable)
    p.model_reader = getattr(p, "model_reader", "California")
    p.l1_resolution = getattr(p, "l1_resolution", 1E3)
    p.f0 = getattr(p, "f0", 5.4e9)


def make_default_lut(p):
    # LUT
    p.lut_wind_range = getattr(p, 'lut_wind_range', (4, 25, 1))
    p.lut_iwa_range = getattr(p, 'lut_iwa_range', (0.84, 2, 0.05))
    p.lut_incidence_range = getattr(p, 'lut_incidence_range', (250e3, 10))
    p.save_iwa = getattr(p, 'save_iwa', True)


def make_default_fwd(p):
    # Dynamical model parameters
    p.model_run = getattr(p, 'model_run', 'California')
    p.scn_file = getattr(p, 'scn_file', 'ocean_lionel.mat')
    p.sizeaz = getattr(p, 'sizeaz', [200E3, 210E3])
    p.sizer = getattr(p, 'sizer', [300E3, 310E3])

    # Wave model parameters
    p.run = getattr(p, 'run', 'R13')
    _dirf = os.path.join('stereoid', 'assets', 'test',
                         f'specCal_{p.run}.xarray')
    p.swan_file = getattr(p, 'swan_file', _dirf)
    p.swan_spectra = getattr(p, "swan_spectra", True)
    p.read_from_netcdf = getattr(p, 'read_from_netcdf', False)
    p.fetch = getattr(p, 'fetch', 100e3)
    p.k_l = getattr(p, 'k_l', None)


def make_default_inv(p):
    p.dx = getattr(p, 'dx', 1)
    p.spec_samp = tolist(getattr(p, 'spec_samp', [10, 10]))
    if len(p.spec_samp) < 2:
        p.spec_samp = [p.spec_samp[0], p.spec_samp[0]]
    p.sigma_imacs = getattr(p, 'sigma_imacs', [2E-6, 8E-6])
    p.sigma_dir0 = getattr(p, 'sigma_dir0', [1, 10])
    p.sigma_norm0 = getattr(p, 'sigma_norm0', [1.7, 0.8])
    p.pyramid_factor = getattr(p, 'pyramid_factor', [10, 1])
    p.fetch = getattr(p, 'fetch', 500E3)
    p.model_file = getattr(p, 'model_file', None)
    p.norm0 = getattr(p, 'norm0', None)
    p.dir0 = getattr(p, 'dir0', None)
    p.threshold_cost = getattr(p, 'threshold_cost', 40)
    p.threshold_nrcs = getattr(p, 'threshold_nrcs', 1)
    p.filter_nrcs_length = getattr(p, 'filter_nrcs_length', 5)
    p.weight_imacs = getattr(p, 'weight_imacs')
    p.weight_nrcs = getattr(p, 'weight_nrcs')


def read_fwd_config(fwd_config):
    par = cfg.ConfigFile(fwd_config)
    
    # FIXME: this is a bit stupid
    if type(getattr(par,'k_l')) is str:
        if getattr(par,'k_l') == 'None':
            setattr(par,'k_l',None)

    # Mission config
    mission_config = cfg.ConfigFile(getattr(par,'mission_config_file'))
    dau = getattr(getattr(mission_config,'formation_primary'),'dau')[0]
    setattr(par,'dau',dau)
    b_ati = getattr(getattr(mission_config,'hrmny_2021_tripple'),'azimuth_spacing') * 2
    setattr(par,'b_ati',b_ati)
    az_res_dct = {"WM": 5, "IWS": 20}
    setattr(par,'az_res',az_res_dct[getattr(par,'mode')])

    # -- Set path variables
    # Result directory
    run_name = getattr(par,'run_name')
    main_out = os.path.join(getattr(par,'main_path'),'RESULTS/' + run_name)
    setattr(par,'main_out',main_out)
    
    # Filename pattern for output generated by this run
    model_run = getattr(par,'model_run')
    spec_run = getattr(par,'spec_run')
    txpol = getattr(par,'txpol')
    spec_samp = [int(getattr(par,'spec_samp')[0]),int(getattr(par,'spec_samp')[1])]
    setattr(par,'spec_samp',spec_samp)
    pattern = f'{model_run}_{spec_run}_{run_name}_{int(dau/1000):03d}'

    setattr(par,'sigma_file',os.path.join(main_out, f'Backscatter_{pattern}.nc'))
    setattr(par,'Doppler_file',os.path.join(main_out, f'Doppler_{pattern}.nc'))
    setattr(par,'spectra_file',os.path.join(main_out, f'Spectra_{pattern}_{spec_samp[0]:02d}.nc'))
    setattr(par,'obs_file',os.path.join(main_out, f'All_obs_{pattern}_{spec_samp[0]:02d}_{txpol}'))
    setattr(par,'obs_nonoise_file',os.path.join(main_out, f'All_obs_nonoise_{pattern}_{spec_samp[0]:02d}_{txpol}'))

    return par

def read_inv_config(inv_config):
    par = cfg.ConfigFile(inv_config)

    # Mission config
    mission_config = cfg.ConfigFile(getattr(par,'mission_config_file'))
    dau = getattr(getattr(mission_config,'formation_primary'),'dau')[0]
    setattr(par,'dau',dau)
    b_ati = getattr(getattr(mission_config,'hrmny_2021_tripple'),'azimuth_spacing') * 2
    setattr(par,'b_ati',b_ati)

    # Fwd config
    # fwd_config = cfg.ConfigFile(getattr(par,'fwd_config_file'))

    # -- Set path variables
    # Result directory
    main_out = os.path.join(getattr(par,'fwd_model_dir'),getattr(par,'run_name'))
    setattr(par,'main_out',main_out)
    
    # Filename pattern for output generated by this run
    # model_run = getattr(fwd_config,'model_run')
    # spec_run = getattr(fwd_config,'spec_run')
    # spec_samp = [int(getattr(fwd_config,'spec_samp')[0]),int(getattr(fwd_config,'spec_samp')[1])]
    # setattr(par,'spec_samp',spec_samp)
    # pattern = f'{model_run}_{spec_run}_{fwd_run_name}_{int(dau/1000):03d}'

    # setattr(par,'sigma_file',os.path.join(main_out, f'Backscatter_{pattern}.nc'))
    # setattr(par,'Doppler_file',os.path.join(main_out, f'Doppler_{pattern}.nc'))
    # setattr(par,'spectra_file',os.path.join(main_out, f'Spectra_{pattern}_{spec_samp[0]:02d}.nc'))
    # setattr(par,'obs_file',os.path.join(main_out, f'All_obs_{pattern}_{spec_samp[0]:02d}'))
    # setattr(par,'obs_nonoise_file',os.path.join(main_out, f'All_obs_nonoise_{pattern}_{spec_samp[0]:02d}'))

    # data_pattern = {'nrcs': f'nrcs_L1_All_obs_{pattern}_10.nc',
    #                 'dop': f'dop_L1_All_obs_{pattern}_10.nc',
    #                 'imacs': f'imacs_L1_All_obs_{pattern}_10.nc',
    #                 'cut_off': f'cut_off_L1_All_obs_{pattern}_10.nc',
    #                }
    # setattr(par,'data_pattern',data_pattern)

    # setattr(par,'model_file',os.path.join(main_out, f'All_obs_{pattern}_10.pyo'))

    # t = datetime.now().strftime('%Y-%m-%d_%H%M')
    # setattr(par,'out_file',f'L2_{pattern}_{t}')

    # FIXME: this is a bit stupid
    if type(getattr(par,'dir0')) is str:
        if getattr(par,'dir0') == 'None':
            setattr(par,'dir0',None)

    if type(getattr(par,'norm0')) is str:
        if getattr(par,'norm0') == 'None':
            setattr(par,'norm0',None)

    return par

def run_stereoid_fwd(fwd_config):
    
    # -- Read parameter config file
    par             = read_fwd_config(fwd_config)
    
    # Save some params that are used a lot
    dau             = getattr(par,'dau')
    inc_near          = np.deg2rad(getattr(par,'inc_near'))
    sizeaz          = getattr(par,'sizeaz')
    sizer           = getattr(par,'sizer')
    rot_angle       = getattr(par,'rot_angle')
    scene_file      = getattr(par,'scene_file')
    l1_resolution   = getattr(par,'l1_resolution')
    lambda_min      = getattr(par,'lambda_min')
    lambda_max      = getattr(par,'lambda_max')
    obs_file        = getattr(par,'obs_file')

    # -- Observation geometry
    # FIXME this should be called the near range incidence angle, or something like that.
    logger.info("Build observation and geometry")
    obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), inc_near, dau=dau)

    # -- Observation Performance
    fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)

    # -- Read model Data and SWAN spectra
    logger.info("Read in model data.")
    
    # Set the model reader
    model_readers = {"California" : read_scenario_California.read_scenario_California,
                     "DALES": read_scenarios.read_scenario_DALES_KNMI,
                     "Ifremer": read_scenarios.read_scenario_ifremer}
    reader = model_readers[getattr(par,'model_reader')]
    
    model, _ = scene_tools.read_scene(scene_file,sizeaz,sizer,reader,rot_angle,l1_resolution)
    
    logger.info(f"Model data loaded using the {reader} reader.")
    model_shape = model["sst"].shape
    
    # FIXME We need to read WWIII spectra where available
    if getattr(par,'swan_spectra'):
        if getattr(par,'read_from_netcdf'):
            swan_nc_file = scene_tools.construct_swan_filepath(getattr(par,'swan_file'), getattr(par,'swan_dir'), sizeaz, sizer)
            logger.info(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
            ws = xr.open_dataset(swan_nc_file)
        else:
            logger.info(f"Read SWAN spectra from SWAN model at {getattr(par,'swan_file')}.")
            ws = scene_tools.read_swan_spectra(getattr(par,'swan_file'), sizeaz, sizer,getattr(par,'swan_as_nc'), rot_angle)
            ind = np.isnan(ws['efth'][0, :, 0, 0].values)
            ws['efth'][0, ind, :, :] = ws['efth'][0, 0, :, :]
            # find the index of the first element that is not nan
            not_nan_index = (~ind).nonzero()[0][0]
            # nonzero returns a tuple of an array so index twice
            ws['efth'][0, ind, :, :] = ws['efth'][0, not_nan_index, :, :]
    
    # At the moment the only two choices for spectra are SWAN and WW3.
    # If we don't have SWAN spectra then we assume WW3 data.
    else:
        logger.info(f"Reading WWIII long-wave spectra from netCDF file at {getattr(par,'swan_file')}")
        ws = xr.open_dataset(getattr(par,'swan_file'))
        # if "latitude" not in ws.coords:
        #     ws = ws.rename_vars({"latitude": "latitude_buoy", "longitude": "longitude_buoy"})
        #     ws = ws.expand_dims({"longitude": model["lon"][0], "latitude": model["lat"][:, 0]})
        # Rename the WWIII variable names to match those expected by the SWB
        ws = ws.rename(WW3_VARIABLE_NAMES_MAP)
        # Drop unused dimension
        to_drop = list(set(ws.data_vars.keys()) - WW3_VARIABLES_TO_KEEP)
        ws = ws.drop_vars(to_drop)
        ws = ws.drop_dims("string40")
        ws = ws.squeeze("site", drop=True).expand_dims(
            {"site": np.arange(model["sst"].size)}
        )
        # Change order of dimensions to match those of SWAN.
        ws = ws.transpose("time", "site", "freq", "dir")
        # Convert the spectrum from m^2 Hz^-1 rad^-1 to m^2 Hz^-1 degree^-1
        ws["efth"] = ws.efth * np.pi / 180
        # Convert from the oceanographic convention to the nautical to
        # match our saved SWAN data.
        ws = ws.assign_coords({"dir": (ws.dir + 180) % 360})
        ws = ws.sortby("dir")
    
    # adjust observation geometry to match the width of model's swath
    shp1 = model_shape[1]
    _spac = np.arange(shp1).reshape((1, shp1)) * model["dx"]
#    _spac = np.median(_spac)*np.ones((1,shp1))# NOTE added OWEN for constant incident angle hypothetical
    # set_swath modifies the properties of obs_geo!
    obs_geo.concordia.set_swath(inc_near, _spac)
    obs_geo.discordia.set_swath(inc_near, _spac)

    # -- Spectrum for short waves
    logger.info("Spectrum for short waves")
    # The next line computes the transfer functions that will be used later to  model
    # the effect of surface currrent gradients and wind variations on the small waves
    # with some assumptions (transfer functions computed on mean wind)
    mod_transfer, wn = spectrum_tools.spectrum_short_waves_swan(
        model, lambda_min, lambda_max, getattr(par,'n_k'), fetch=getattr(par,'fetch')
    )

    # -- Polarimetric bistatics backscatter and Doppler
    dic_geometry = {"inc": np.stack((obs_geo.concordia.inc_m[0],
                                        obs_geo.concordia.inc_b[0],
                                        obs_geo.discordia.inc_b[0]), axis=-1),
                    "bist_ang": np.stack((np.zeros_like(obs_geo.concordia.bist_ang[0]),
                                             obs_geo.concordia.bist_ang[0],
                                             obs_geo.discordia.bist_ang[0]),
                                            axis=-1),
                    "grg": obs_geo.concordia.gr[0],
                    "az": np.arange(0, model_shape[0], 1) * model["dy"],
                    }
    
    if any(item in getattr(par,'l1_variables') for item in ("Doppler", "Backscatter")):
        logger.info("Polarimetrics backscatter and Doppler")
        _res = bkscatter_doppler.backscatter_doppler(
            ws,
            model,
            obs_geo, 
            mod_transfer,
            wn,
            f0=co.f_c,
            spec_type=getattr(par,'spec_type_doppler_backscatter'),
            pol=getattr(par,'txpol'),
            rxpol=getattr(par,'rxpolbase'),
            progress_bar=getattr(par,'progress_bar'),
            fetch=getattr(par,'fetch'),
            k_l=getattr(par,'k_l'),
            add_current_Doppler=getattr(par,'add_current_Doppler')
        )
        nrcsd, covd, dopd, q, nrcs_mono, dop_mono, tsc_dop = _res
        os.makedirs(getattr(par,'main_out'), exist_ok=True)
        
        # -- Co and cross backscatter and Doppler
        # TODO we ll use the monoeq2bistatic function to create the covariance
        # matrices with the correct correlation between the polarizations
        # We ll also have to think a bit how we treat the noise, which is now
        # implemented for the diagonal elements of the covariance but not for
        # the cross terms, where the expected value is zero but the variance
        # isn't.
        # A bit of thinking and validation required.
        
        # -------- # NOTE added Owen ----------
        k0 = np.pi * 2 * co.f_c / co.c
        fact = k0 / np.pi * np.sin(obs_geo.concordia._inc_m)
        
        polarization = getattr(par,'txpol')
        cross_pol = "H" if polarization.upper() == "V" else "V" 
        # -------- # NOTE added Owen ----------

        dic_final = {"wn": wn, "model": model, "nrcs": nrcsd,
                     "dop": dopd, "cov": covd, 
                     
                     # -------- # NOTE added Owen ----------
                     "q": dict(S1 = {polarization : q, cross_pol : q},
                                    HA = {'M' : np.nan*np.zeros_like(q), 'm' : np.nan*np.zeros_like(q)},
                                    HB = {'M' : np.nan*np.zeros_like(q), 'm' : np.nan*np.zeros_like(q)}), 
                     "nrcs_wb": dict(S1 = {polarization : nrcs_mono['wave_breaking'], cross_pol : nrcs_mono['wave_breaking_cross']},
                                    HA = {'M' : np.nan*np.zeros_like(nrcs_mono['wave_breaking']), 'm' : np.nan*np.zeros_like(nrcs_mono['wave_breaking_cross'])},
                                    HB = {'M' : np.nan*np.zeros_like(nrcs_mono['wave_breaking']), 'm' : np.nan*np.zeros_like(nrcs_mono['wave_breaking_cross'])}), 
                     "nrcs_specular": dict(S1 = {polarization : nrcs_mono['specular'], cross_pol : np.nan*np.zeros_like(nrcs_mono['specular'])},
                                          HA = {'M' : np.nan*np.zeros_like(nrcs_mono['specular']), 'm' : np.nan*np.zeros_like(nrcs_mono['specular'])},
                                          HB = {'M' : np.nan*np.zeros_like(nrcs_mono['specular']), 'm' : np.nan*np.zeros_like(nrcs_mono['specular'])}), 
                     "nrcs_Bragg": dict(S1 = {polarization : nrcs_mono['Bragg'], cross_pol : np.nan*np.zeros_like(nrcs_mono['Bragg'])},
                                       HA = {'M' : np.nan*np.zeros_like(nrcs_mono['Bragg']), 'm' : np.nan*np.zeros_like(nrcs_mono['Bragg'])},
                                       HB = {'M' : np.nan*np.zeros_like(nrcs_mono['Bragg']), 'm' : np.nan*np.zeros_like(nrcs_mono['Bragg'])}), 
                     "dop_wb": dict(S1 = {polarization : fact * dop_mono['wave_breaking'], cross_pol : fact * dop_mono['wave_breaking_cross']},
                                    HA = {'M' : np.nan*np.zeros_like(dop_mono['wave_breaking']), 'm' : np.nan*np.zeros_like(dop_mono['wave_breaking_cross'])},
                                    HB = {'M' : np.nan*np.zeros_like(dop_mono['wave_breaking']), 'm' : np.nan*np.zeros_like(dop_mono['wave_breaking_cross'])}), 
                     "dop_specular": dict(S1 = {polarization : fact * dop_mono['specular'], cross_pol : np.nan*np.zeros_like(dop_mono['specular'])},
                                          HA = {'M' : np.nan*np.zeros_like(dop_mono['specular']), 'm' : np.nan*np.zeros_like(dop_mono['specular'])},
                                          HB = {'M' : np.nan*np.zeros_like(dop_mono['specular']), 'm' : np.nan*np.zeros_like(dop_mono['specular'])}), 
                     "dop_Bragg": dict(S1 = {polarization : fact * dop_mono['Bragg'], cross_pol : np.nan*np.zeros_like(dop_mono['Bragg'])},
                                       HA = {'M' : np.nan*np.zeros_like(dop_mono['Bragg']), 'm' : np.nan*np.zeros_like(dop_mono['Bragg'])},
                                       HB = {'M' : np.nan*np.zeros_like(dop_mono['Bragg']), 'm' : np.nan*np.zeros_like(dop_mono['Bragg'])}), 
                     "dop_tsc": dict(S1 = {polarization : tsc_dop[:, :, 0], cross_pol : tsc_dop[:, :, 0]}, # NOTE does not need multiplication with factor, already done
                                     HA = {'M' : np.nan*np.zeros_like(tsc_dop[:, :, 0]), 'm' : np.nan*np.zeros_like(tsc_dop[:, :, 0])},
                                     HB = {'M' : np.nan*np.zeros_like(tsc_dop[:, :, 0]), 'm' : np.nan*np.zeros_like(tsc_dop[:, :, 0])}) 
                    # -------- # NOTE added Owen ----------
        }

        dic_final |= dic_geometry
        nfile = f"{getattr(par,'obs_nonoise_file')}.pyo"
        with open(nfile, "wb") as pf:
            pickle.dump(dic_final, pf)
        nfile = f"{getattr(par,'obs_nonoise_file')}.nc"
        write_tools.save_scene(nfile, [
            "nrcs", 
            "dop", 
            "q",
            "nrcs_wb",
            "nrcs_specular",
            "nrcs_Bragg",
            "dop_wb",
            "dop_specular",
            "dop_Bragg",
            "dop_tsc"
            ], dic_final,
                               global_attr=par)
        
        logger.info(f"\nSaved the NRCS and Doppler in:\n{os.path.dirname(nfile)}.\n")
        if getattr(par,'noise') is True:
            # REVIEW I'm only passing one of the two ObsGeos. Should we
            # consider both geometries for the noise?
            dgeom = {
                "obs_geo": obs_geo.concordia,
                "fstr_dual": fstr_dual,
                "fstr_ati": fstr_ati,
                "fstr_s1": fstr_s1,
            }
            # FIXME: this is initialiting the radar model and running it;
            # that should not be in forward_models.
            nrcsd_o, dopd_o, isv_o, dgeom = bkscatter_doppler.add_noise(nrcsd, dopd, model["dx"], par, f0=co.f_c, dic_geom=dgeom) #type: ignore

            dic_final["nrcs"] = nrcsd_o
            dic_final["dop"] = dopd_o

            nfile = f"{getattr(par,'obs_file')}.pyo"
            with open(nfile, "wb") as pf:
                pickle.dump(dic_final, pf)
            nfile = f"{getattr(par,'obs_file')}.nc"
            write_tools.save_scene(nfile, ["nrcs", "dop"], dic_final,global_attr=par)

            _str = "\nSaved the NRCS and Doppler with noise"
            logger.info(f"{_str} in:\n{os.path.dirname(nfile)}.\n")
        
        # -- Save model data in netcdf
        nfile = f'{obs_file}_model.nc'
        setattr(par,'description',"Model interpolated on swath")
        list_model_key = ("longitude", "latitude", "sst", "tsc_v", "tsc_u", "wnd_u","wnd_v")

        # In case our model outputs come from MARS and WWIII, then add SSHA and Hs to the model variables to save
        if getattr(par,'model_reader') == "Ifremer":
            list_model_key = ("ssha", "hs", *list_model_key)
        dicm = {}
        for key in list_model_key:
            dicm[key] = dic_final["model"][key]
        write_tools.save_L2(nfile, dicm, global_attr=par)
    dic_geometry_s = {}
    for key in dic_geometry.keys():
        dic_geometry_s[key] = dic_geometry[key][::int(getattr(par,'spec_samp')[1])]
    
    # -- Polarimetric SAR co-spectra, cross-spectra imacs and cut_off
    if any(item in getattr(par,'l1_variables') for item in ["imacs", "cut_off"]):
        logger.info("SAR co-spectra, cross-spectra, iMACS and Cut Off")
        co_spec, cr_spec, macs, cutoff, incidence, coords = spectrum_tools.make_SAR_spectra(
        #_specres = spectrum_tools.make_SAR_spectra(
            ws,
            model,
            obs_geo, #type: ignore
            mod_transfer,
            wn,
            getattr(par,'spec_samp'),
            getattr(par,'SAR_spectra_lambda_max'),
            getattr(par,'SAR_spectra_looks'),
            k_r=k0,
            pol=getattr(par,'txpol'),
            rxpol=getattr(par,'rxpolbase'),
            swell=False,
            spec_type=getattr(par,'spec_type_imacs_cutoff'),
            fetch=getattr(par,'fetch'),
            k_l=getattr(par,'k_l'),
            noise=getattr(par,'SAR_spectra_noise'),
            progress_bar=True,
        )
        for key in ("longitude", "latitude"):
            model[key] = coords[key]

        dic_final = {"wn": wn, "model": model, "cospectrum": co_spec,
                     "cross-spectrum": cr_spec,
                     "imacs": macs, "cut_off": cutoff}
        dic_final |= dic_geometry_s
        
        write_tools.save_l1c(dic_final,par)

        nfile = f"{obs_file}_sar.pyo"
        with open(nfile, "wb") as pf:
            pickle.dump(dic_final, pf)
        
        nfile = f"{obs_file}.nc"
        write_tools.save_scene(nfile, ["imacs", "cut_off"], dic_final,global_attr=par)
        logger.info(f"\nSaved imacs and cut_off in:\n{os.path.dirname(nfile)}.\n")
        print(f"Saved imacs and cut_off in:\n{os.path.dirname(nfile)}.")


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
    make_default(par)
    make_default_lut(par)
    THREADS = par.nprocessor
    pool = multiprocessing.Pool(THREADS)

    logger.info("Build observation and geometry")
    # Observation geometry
    incident = np.deg2rad(par.incident_angle)
    obs_geo = obs_tools.build_geometry(par.parfile, incident,
                                       dau=par.dau)

    logger.debug("Prepare jobs")

    # Specification for the case of the LUT:
    range_length, nb_points = par.lut_incidence_range
    list_key_param = ["lambda_min", "lambda_max", "n_k", "txpol", "rxpolbase",
                      "progress_bar", "obs_nonoise_file", "main_out",
                      "save_iwa", "spec_samp", "list_variable",
                      "SAR_spectra_lambda_max", "SAR_spectra_looks", "k_l"]
    from_param = {}
    for key in list_key_param:
        from_param[key] = getattr(par, key)
    
    # inverses wave age
    iwa = tools.arange_phil(par.lut_iwa_range[0], par.lut_iwa_range[1],par.lut_iwa_range[2])

    _spac = np.linspace(0, range_length,
                           num=nb_points).reshape((1, nb_points))
    # set_swath modifies the properties of obs_geo!
    obs_geo.concordia.set_swath(incident, _spac)
    obs_geo.discordia.set_swath(incident, _spac)
    jobs = []
    wi = par.lut_wind_range
    logger.debug("Launch jobs")
    
    for _wnd_norm in tools.arange_phil(wi[0], wi[1], wi[2]):
        for _iwa in iwa:
            job = (_wnd_norm, _iwa, nb_points, from_param, obs_geo)
            jobs.append(job)
            
    
    logger.info(par.main_out)
    
    num_jobs = len(jobs)
    run_time = 1.25 * num_jobs / 24 / par.nprocessor
    logger.info('Estimated run time = ' + str(run_time))
    
    pool.map(worker_lut, jobs)
    pool.close()
    
    
    # for _job in jobs:
    #     worker_lut(_job)
    #     num_done = num_done + 1
    #     print('Done ' + str(num_done) + ' of ' + str(num_jobs))
    
    _path,  _file = os.path.split(par.obs_file)
    if par.save_iwa is False:
        pattern = r"wind_(?P<wind>\d{2})_fetch_(?P<fetch>\d{6}).nc"
        if "Doppler" in par.list_variable:
            _pat = f"dop_{_file}"
            write_tools.aggregate_luts_fetch(_pat, pattern, par.main_out)
        if "Backscatter" in par.list_variable:
            _pat = f"nrcs_{_file}"
            write_tools.aggregate_luts_fetch(_pat, pattern, par.main_out)
        if "imacs" in par.list_variable:
            _pat = f"imacs_{_file}"
            write_tools.aggregate_luts_fetch(_pat, pattern, par.main_out)
        if "cut_off" in par.list_variable:
            _pat = f"cut_off_{_file}"
            write_tools.aggregate_luts_fetch(_pat, pattern, par.main_out)

    else:
        pattern = r"wind_(?P<wind>\d{2})_iwa_(?P<iwa>\d{3}).nc"
        if "Doppler" in par.list_variable:
            _pat = f"dop_{_file}"
            write_tools.aggregate_luts_iwa(_pat, pattern, par.main_out)
        if "Backscatter" in par.list_variable:
            _pat = f"nrcs_{_file}"
            write_tools.aggregate_luts_iwa(_pat, pattern, par.main_out)
        if "imacs" in par.list_variable:
            _pat = f"imacs_{_file}"
            write_tools.aggregate_luts_iwa(_pat, pattern, par.main_out)
        if "cut_off" in par.list_variable:
            _pat = f"cut_off_{_file}"
            write_tools.aggregate_luts_iwa(_pat, pattern, par.main_out)


def worker_lut(*args):
    _wnd_norm, _iwa, nb_points, par, obs_geo = args[0]
    # dimensionless fetch scalar
    X_0 = 22E3
    g = 9.81
    # compute fetch from iwa
    X = np.arctanh((_iwa / 0.84) ** (-1/0.75)) ** (1 / 0.4) * X_0
    k_0 = g / _wnd_norm ** 2
    fetch = X / k_0
    ws = None
    if ~np.isfinite(fetch):
        return None

    # model dict should contain wnd_u, wnd_v, wnd_norm, wnd_anomaly
    model = scene_tools.generate_wind(nb_points, _wnd_norm)
    # Spectrum for short waves
    logger.info("Spectrum for short waves")
    mod_transfer, wn = spectrum_tools.spectrum_short_waves_swan(
        model, par["lambda_min"], par["lambda_max"], par["n_k"], fetch=fetch
    )
    # override model transfer functions
    # FIXME: I do not think this is really necessary, but it is a precaution
    mod_transfer['ux'] = np.zeros(mod_transfer['ux'].shape)
    mod_transfer['uy'] = np.zeros(mod_transfer['ux'].shape)
    mod_transfer['vx'] = np.zeros(mod_transfer['ux'].shape)
    mod_transfer['vy'] = np.zeros(mod_transfer['ux'].shape)



    iwn = int(_wnd_norm*10)
    fm = int(fetch)
    wan = int(_iwa*100)
    _obsf = par["obs_nonoise_file"]

    # Polarimetric bistatics backscatter and Doppler
    if any(ite in par["list_variable"] for ite in ("Doppler", "Backscatter")):
        logger.info("Polarimetrics backscatter and Doppler")
        _res = bkscatter_doppler.backscatter_doppler(
            ws,
            model,
            obs_geo,
            mod_transfer,
            wn,
            pol=par["txpol"],
            spec_type="LUT",
            rxpol=par["rxpolbase"],
            progress_bar=par["progress_bar"],
            fetch=fetch,
            k_l=par["k_l"]
        )
        # nrcs_mono, dop_mono, q, nrcs_bi1, dop_bi1, nrcs_bi2, dop_bi2 = _res
        nrcsd, covd, dopd, q = _res

        os.makedirs(par["main_out"], exist_ok=True)
        # Co and cross backscatter and Doppler
        # TODO we will use the monoeq2bistatic function to create the
        # covariance matrices with the correct correlation between the
        # polarizations
        # We will also have to think a bit how we treat the noise, which is now
        # implemented for the diagonal elements of the covariance but not for
        # the cross terms, where the expected value is zero but the variance
        # isn't.
        # A bit of thinking and validation required.
        incidence = np.rad2deg(nrcsd["incidence"])
        nrcsd.pop("incidence", None)

        dic_final = {"wn": wn, "model": model, "nrcs": nrcsd, "dop": dopd,
                     "cov": covd}
        wnd_dir = np.rad2deg(dic_final['model']['wnd_dir'][:, 0])
        dic_dim = {'wind_direction': wnd_dir,
                   'incidence': incidence,
                   'wind_norm': dic_final['model']['wnd_norm'][0, 0],
                   'fetch': fetch,
                   'wave_age': _iwa,
                   }
        if par["save_iwa"]:
            _pat = f"{_obsf}wind_{iwn:02d}_iwa_{wan:03d}"
        else:
            _pat = f"{_obsf}wind_{iwn:02d}_fetch_{fm:06d}"
        # nfile = f"{_pat}.pyo"
        # with open(nfile, "wb") as pf:
        #    pickle.dump(dic_final, pf)
        nfile = f"{_pat}.nc"
        write_tools.save_lut(nfile, dic_final, dic_dim, ["nrcs", "dop"])
    if any(item in par["list_variable"] for item in ("imacs", "cut_off")):
        logger.info("SAR co-spectra, cross-spectra, iMACS and Cut Off")
        _msar = spectrum_tools.make_SAR_spectra
                
        _specres = _msar(ws, model, obs_geo, mod_transfer, wn,
                         par["spec_samp"], par["SAR_spectra_lambda_max"],
                         par["SAR_spectra_looks"], pol=par["txpol"],
                         rxpol=par["rxpolbase"], swell=False,
                         spec_type="LUT", fetch=fetch, k_l=par["k_l"],
                         noise=False, progress_bar=True)
        dic_final = {"wn": wn, "model": model, "cospectrum": _specres[0],
                     "cross-spectrum": _specres[1],
                     "imacs": _specres[2], "cut_off": _specres[3]}
        wnd_dir = np.rad2deg(dic_final['model']['wnd_dir'][:, 0])
        dic_dim = {'wind_direction': wnd_dir,
                   'incidence': np.rad2deg(_specres[4]),
                   'wind_norm': dic_final['model']['wnd_norm'][0, 0],
                   'fetch': fetch,
                   'wave_age': _iwa,
                   }
        if par["save_iwa"]:
            _pat = f"{_obsf}wind_{iwn:03d}_iwa_{wan:03d}"
        else:
            _pat = f"{_obsf}wind_{iwn:03d}_fetch_{fm:06d}"
        nfile = f"{_pat}.nc"

        
        write_tools.save_lut(nfile, dic_final, dic_dim, ["imacs", "cut_off"])

def conv2(x, y, mode='same'):
    return np.rot90(convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)

def run_inversion(inv_config):
    ''' reconstruct wind and current using inversion algorithm '''
    import stereoid.oceans.inversion.retrieval_tools as retrieval_tools

    par = read_inv_config(inv_config)

    lut_directory = getattr(par,'lut_directory')
    lut_pattern = getattr(par,'lut_pattern')
    normalise_imacs = getattr(par,'normalise_imacs')
    filt_imacs = getattr(par,'filt_imacs')
    filt_cutoff = getattr(par,'filt_cutoff')
    filt_type = getattr(par,'filt_type')
    l1_dir = getattr(par,'main_out')
    # data_pattern = getattr(par,'data_pattern')

    # make_default_inv(par)

    # # -- Read Lut
    logger.info('Read LUT')
    list_lut = {}
    for key in ('nrcs', 'dop', 'imacs', 'cut_off'):
        lut_file = f'{key}_{lut_pattern}'
        list_lut[key] = {'file': os.path.join(lut_directory, lut_file)}
    _lut = retrieval_tools.read_lut(list_lut)

    # -- Read L1 data
    logger.info('Read Data')
    
    l1_data, cutoff_data, imacs_data = retrieval_tools.read_L1_xr(l1_dir)
    longitude = l1_data['longitude'].values
    latitude = l1_data['latitude'].values
    incident = l1_data['inc'].values

    # Put read data into form expected by program
    # FIXME: implement xarray throughout processing
    dic_l1 = {}
    dic_l1['nrcs'] = l1_data['nrcs'].values
    dic_l1['dop'] = l1_data['dop'].values
    dic_l1['cut_off'] = cutoff_data['cut_off']
    dic_l1['imacs'] = imacs_data['imacs'].values

    # Read some attributes from the fwd model data
    fetch = l1_data.attrs['fetch']
    scenario = l1_data.attrs['scenario']
    swan_run = l1_data.attrs['swan_run']

    # for key in ('nrcs', 'imacs', 'dop', 'cut_off'):
    #     _pat = os.path.join(getattr(par,'main_out'), f'{[key]}')
        
    #     dic_l1[key], lon, lat, inc = retrieval_tools.read_L1(_pat, key, normalise_imacs=normalise_imacs)
    #     if key == 'nrcs':
    #         longitude = lon
    #         latitude = lat
    #         incident = np.array(inc)

    for key, value in dic_l1.items():
        # the imacs and cutoff have to be resampled as they are generated on a lower resolution than the NRCS
        if key == 'cut_off' or key == 'imacs':
            resampled_array = np.zeros_like(dic_l1["nrcs"])

            for i_sat in range(value.shape[2]):
                for i_pol in range(value.shape[3]):

                    # this gives the opportunity to filter the imacs and cutoff before resampling
                    if filt_imacs != None and key == 'imacs':

                        if filt_type == 'median':
                            dic_l1[key][..., i_sat, i_pol] = median_filter(dic_l1[key][..., i_sat, i_pol],
                                                                           (filt_imacs, filt_imacs))
                        else:
                            sig = filt_imacs*1.
                            n = np.arange(-3 * sig, 3 * sig + 1)
                            filt = np.outer(np.exp(-0.5 * n ** 2 / sig ** 2), np.exp(-0.5 * n ** 2 / sig ** 2))
                            filt = filt / np.sum(filt)
                            dic_l1[key][..., i_sat, i_pol]=conv2(dic_l1[key][..., i_sat, i_pol],filt,'same')

                    if filt_cutoff != None and key == 'cut_off':
                        if filt_type == 'median':
                            dic_l1[key][..., i_sat, i_pol] = median_filter(dic_l1[key][..., i_sat, i_pol],
                                                                       (filt_cutoff, filt_cutoff))
                        else:
                            sig = filt_cutoff*1.
                            n = np.arange(-3 * sig, 3 * sig + 1)
                            filt = np.outer(np.exp(-0.5 * n ** 2 / sig ** 2), np.exp(-0.5 * n ** 2 / sig ** 2))
                            filt = filt / np.sum(filt)
                            dic_l1[key][..., i_sat, i_pol]=conv2(dic_l1[key][..., i_sat, i_pol],filt,'same')

                    # this removes the iwa dependence, so that cut_off is not used in the minimization
                    if getattr(par,'no_iwa') == 1 and key == 'cut_off':
                        dic_l1[key][..., i_sat, i_pol]=0
                        print('Warning! No iwa considered. Only for retrieval type 2.')

                    # resampling of the imacs and cutoff
                    resampled_array[..., i_sat, i_pol] = dr_resample.lincongrid2d(dic_l1[key][..., i_sat, i_pol], dic_l1["nrcs"].shape[0:2])
            dic_l1[key] = resampled_array

    # # -- Read Model
    run_name = getattr(par,'run_name')
    norm0 = getattr(par,'norm0')
    dir0 = getattr(par,'dir0')
    rfac = getattr(par,'pyramid_factor').astype(int)
    dau = getattr(par,'dau')
    model_file = os.path.join(l1_dir,f'All_obs_{scenario}_{swan_run}_{run_name}_{int(dau/1000)}_10.pyo')

    logger.info('Read Model')
    dic_model = read_tools.get_model_data(model_file, norm0, dir0, longitude.shape)

    # # -- Compute Geometry
    logger.info('Compute Geometry')
    obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), incident, dau=getattr(par,'dau'))

    # # -- Initialize retrieval
    logger.info('Retrieve wind and currents')
    fwdm, retm = retrieval_tools.fwd_model_rim(_lut, obs_geo, par)

    # # -- Retrieve wind
    wind_u, wind_v, dca = retrieval_tools.retrieve_wind(dic_l1, 
                                                        retm, 
                                                        fetch=fetch,
                                                        norm0=dic_model['wnd_norm'],
                                                        dir0=dic_model['wnd_dir'],
                                                        sigma_imacs=getattr(par,'sigma_imacs'),
                                                        sigma_dir0=getattr(par,'sigma_dir0'),
                                                        sigma_norm0=getattr(par,'sigma_norm0'),
                                                        rfac=rfac,
                                                        threshold_j=getattr(par,'threshold_cost'),
                                                        threshold_nrcs=getattr(par,'threshold_nrcs'),
                                                        filter_nrcs_length=getattr(par,'filter_nrcs_length'),
                                                        weight_imacs=getattr(par,'weight_imacs'),
                                                        weight_nrcs=getattr(par,'weight_nrcs'),
                                                        )

    # # -- Retrieve current
    tsc_u, tsc_v = retrieval_tools.retrieve_tsc(dic_l1, retm, dca)

    # # -- Save output
    logger.info('Save outputs')
    odic = {'wnd_u': wind_u, 'wnd_v': wind_v, 'dca': dca, 'tsc_u': tsc_u,
            'tsc_v': tsc_v, 'longitude': longitude, 'latitude': latitude}
    
    main_out = getattr(par,'main_out')
    out_file = getattr(par,'out_file')
    out_path = os.path.join(main_out, f'{out_file}.nc')
    os.makedirs(main_out, exist_ok=True)
    with open(out_path, 'wb') as f:
        pickle.dump(odic, f)
    _ = odic.pop('dca')
    write_tools.save_L2(out_path, odic)
    _text = f"\nSaved L2 as {out_path}.\n"
    logger.info(_text)
