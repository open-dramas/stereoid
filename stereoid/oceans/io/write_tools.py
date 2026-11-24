import os
import re
import shutil
import sys
import datetime
import logging
import netCDF4
import numpy as np
import xarray as xr
import glob
import stereoid.utils.tools as tools

DIM_DIRECTION = 'wind_direction'
DIM_INCIDENCE = 'incidence'
DIM_1 = 'nc'
DIM_SAT = "sat"
DIM_POL = "pol"
DIM_GRG = 'grg'
DIM_AZ = 'az'
FILL_VALUE = 1.0e+36


# Define logger level for debug purposes
logger = logging.getLogger(__name__)

list_params_lut = ["incident_angle", "rx_ipc_name", "rx_cpc_name", "mode",
                   "az_res", "b_ati", "txpol", "rxpolbase",
                   "lambda_min", "lambda_max", "n_k"]

list_params_fwd = ["inc_near", "rx_ipc_name", "rx_cpc_name", "mode",
                   "az_res", "b_ati", "txpol", "rxpolbase",
                   "lambda_min", "lambda_max", "n_k", "fetch", #"model",
                   "SAR_spectra_lambda_max", "SAR_spectra_looks"]


def set_global_attributes(fid: netCDF4.Dataset, list_params: list, par):
    for key in list_params:
        setattr(fid, key, getattr(par, key, None))


def write_params(params, pfile):
    """ Write parameters that have been selected to run swot_simulator. """
    with open(pfile, 'w') as f:
        for key in dir(params):
            if not key[0:2] == '__':
                f.write('{} = {}\n'.format(key, params.__dict__[key]))


def set_attributes():
    dic_attr = {}
    _tmp = 'Wind direction counter clockwise from the across track direction'
    dic_attr['wind_direction'] = {'long_name': _tmp,
                                  'unit': 'degree',
                                  'type': 'f4',
                                  'dimension': (DIM_DIRECTION,),
                                  'fill_value': FILL_VALUE}
    dic_attr['incidence'] = {'long_name': 'Incidence angle',
                             'unit': 'degree',
                             'type': 'f4',
                             'dimension': (DIM_INCIDENCE, ),
                             'fill_value': FILL_VALUE}
    dic_attr['wind_norm'] = {'long_name': 'Wind norm',
                             'unit': 'm/s',
                             'type': 'f4',
                             'dimension': (DIM_1,),
                             'fill_value': FILL_VALUE}
    dic_attr['fetch'] = {'long_name': 'Fetch distance',
                         'unit': 'degree',
                         'type': 'f4',
                         'dimension': (DIM_1,),
                         'fill_value': FILL_VALUE}
    dic_attr['hs'] = {'long_name': 'Significant wave height',
                         'unit': 'm',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['wave_age'] = {'long_name': 'Inverse Wave age',
                            'unit': '',
                            'type': 'f4',
                            'dimension': (DIM_1,),
                            'fill_value': FILL_VALUE}
    dic_attr['longitude'] = {'long_name': 'Longitude',
                            'unit': 'degrees East',
                            'type': 'f4',
                            'dimension': (DIM_AZ, DIM_GRG),
                            'fill_value': FILL_VALUE}
    dic_attr['latitude'] = {'long_name': 'Latitude',
                            'unit': 'degrees North',
                            'type': 'f4',
                            'dimension': (DIM_AZ, DIM_GRG),
                            'fill_value': FILL_VALUE}
    dic_attr['inc'] = {'long_name': 'Incidence angle of transmitted signal.',
                            'unit': 'rad',
                            'type': 'f4',
                            'dimension': (DIM_GRG, DIM_SAT),
                            'fill_value': FILL_VALUE}
    dic_attr['bist_ang'] = {'long_name': 'Bistatic angle of companion.',
                            'unit': 'rad',
                            'type': 'f4',
                            'dimension': (DIM_GRG, DIM_SAT),
                            'fill_value': FILL_VALUE}
    dic_attr['wnd_u'] = {'long_name': 'Eastward wind componant',
                         'unit': 'm/s',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}

    dic_attr['wnd_v'] = {'long_name': 'Northward wind componant',
                         'unit': 'm/s',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['tsc_u'] = {'long_name': 'Eastward velocity componant',
                         'unit': 'm/s',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['tsc_v'] = {'long_name': 'Northward velocity componant',
                         'unit': 'm/s',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['sst'] = {'long_name': 'Sea Surface Temperature',
                         'unit': 'degC',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['ssha'] = {'long_name': 'Sea Surface Height Anomaly',
                         'unit': 'm',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG),
                         'fill_value': FILL_VALUE}
    dic_attr['dca'] = {'long_name': 'Doppler Centroid Anomaly',
                         'unit': 'Hz',
                         'type': 'f4',
                         'dimension': (DIM_AZ, DIM_GRG, DIM_SAT),
                         'fill_value': FILL_VALUE}
    return dic_attr

def save_lut(data_out, filename, var_out, par):
    """Write one LUT run (one wind speed and inverse wave age) to NetCDF.

    Parameters
    ----------
    data_out : xarray.Dataset
        Simulated LUT variables.
    filename : str
        Output path without the product suffix and extension.
    var_out : list of str
        Products to write.
    par : drama.io.cfg.ConfigFile
        LUT configuration, the source of the global attributes.

    The ``ascending`` attribute records the orbit direction of the LUT as 1 or
    0. ``prepare_lut`` uses it to decide whether the LUT must be mirrored.
    """
    
    txpol           = getattr(par,'txpol')
    dau             = getattr(par,'dau')
    lambda_min      = getattr(par,'lambda_min')
    lambda_max      = getattr(par,'lambda_max')
    n_k             = getattr(par,'n_k')
    ascending       = int(getattr(par,'ascending',True))   # netCDF attributes cannot be bool
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Look up tables for Harmony project build using stereoid tools"
    
    if 'NRCS' in var_out:
        vars_to_keep = ["nrcs", "nrcs_bragg", "cov_r", "cov_i"]
        list_to_keep = [v for v in vars_to_keep if v in data_out]
        nrcs_out = data_out[list_to_keep]
        nrcs_out.attrs = dict(
            dau=dau,
            txpol=txpol,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            n_k=n_k,
            spec_type_l1b='LUT',
            spec_type_l1c='LUT',
            ascending=ascending,
            created_time=created_time,
            description=description)
        nrcs_out = nrcs_out.drop_vars({'longitude','latitude','phi_r'})
        nrcs_out.to_netcdf(f'{filename}_nrcs.nc')
        
    if 'GDC' in var_out:
        vars_to_keep = ["dop"]
        list_to_keep = [v for v in vars_to_keep if v in data_out]
        dop_out = data_out[list_to_keep]
        dop_out.attrs = dict(
            dau=dau,
            txpol=txpol,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            n_k=n_k,
            spec_type_l1b='LUT',
            spec_type_l1c='LUT',
            ascending=ascending,
            created_time=created_time,
            description=description)
        dop_out.to_netcdf(f'{filename}_gdc.nc')
        
    if 'MACS' in var_out:
        vars_to_keep = ['rmacs','imacs']
        list_to_keep = [v for v in vars_to_keep if v in data_out]
        macs_out = data_out[list_to_keep]
        macs_out.attrs = dict(
            dau=dau,
            txpol=txpol,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            n_k=n_k,
            spec_type_l1b='LUT',
            spec_type_l1c='LUT',
            ascending=ascending,
            created_time=created_time,
            description=description)
        macs_out.to_netcdf(f'{filename}_macs.nc')
        
    if 'cutoff' in var_out:
        vars_to_keep = ["cutoff"]
        list_to_keep = [v for v in vars_to_keep if v in data_out]
        cutoff_out = data_out[list_to_keep]
        cutoff_out.attrs = dict(
            dau=dau,
            txpol=txpol,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            n_k=n_k,
            spec_type_l1b='LUT',
            spec_type_l1c='LUT',
            ascending=ascending,
            created_time=created_time,
            description=description)
        cutoff_out.to_netcdf(f'{filename}_cutoff.nc')


def search_file(pattern: str, path: str, key: str):
    regex = re.compile(pattern).search
    listfile = []
    listwind = []
    listkey = []

    for dir_path, _, filenames in os.walk(path):
        for filename in filenames:
            match = regex(filename)
            if match:
                listfile.append(filename)
                listwind.append(int(match.group("wind")))
                listkey.append(int(match.group(key)))

    _ind = np.argsort(listfile)
    listfile = np.array(listfile)[_ind]
    listwind = np.array(listwind)[_ind]
    listkey = np.array(listkey)[_ind]
    return listfile, listwind, listkey


def aggregate_luts(prod_list: list, path: str, datestr: str, dau: int):
    
    datasets = []
    for prod in prod_list:
        files       = glob.glob(os.path.join(path,f"lut_{datestr}_companion{dau}km_wind_*_iwa_*_{prod}.nc"))
        pattern     = re.compile(r"lut_(?P<datestr>.+?)_companion(?P<dau>\d+)km_wind_(?P<wnd>\d+)_iwa_(?P<iwa>\d+)_(?P<prod>[\w-]+)\.nc")

        for f in files:
            match = pattern.search(f)
            if not match:
                continue

            wnd = float(match.group("wnd"))/10
            iwa = float(match.group("iwa"))/100
            ds  = xr.open_dataset(f)

            # expand dims so we can concatenate later
            ds = ds.expand_dims({
                "wnd_speed": [wnd],
                "iwa": [iwa]
            })
            
            if 'grg' in ds:
                if ds['inc'].ndim > 1:
                    ds['inc'] = np.round(ds['inc'].sel(sat='S1').squeeze(), 4)
                else:
                    ds['inc'] = np.round(ds['inc'].values, 4)
                ds = ds.swap_dims({'grg':'inc'})
                ds = ds.drop_vars('grg')
            else:
                ds['inc'] = np.round(ds['inc'].values, 4)
        
            if 'bist_ang' in ds:
                ds = ds.drop_vars('bist_ang')

            if 'phi_s_me' in ds:
                ds = ds.drop_vars('phi_s_me')
                
            if 'latitude' in ds:
                ds = ds.drop_vars('latitude')
            
            if 'longitude' in ds:
                ds = ds.drop_vars('longitude')
            
            if 'phi_r' in ds:
                ds = ds.drop_vars('phi_r')
                
            if 'phi_s' in ds:
                ds = ds.drop_vars('phi_s')
        
            datasets.append(ds)
    
    combined = xr.combine_by_coords(datasets, combine_attrs="drop_conflicts", join="outer")
    
    # Fix cutoff at 4 m/s
    if 'cutoff' in combined:
        slope = combined['cutoff'].sel(wnd_speed=6.0)-combined['cutoff'].sel(wnd_speed=5.0)
        combined['cutoff'].loc[{'wnd_speed': 4.0}] = combined['cutoff'].sel(wnd_speed=5.0) - slope
        
    combined.to_netcdf(os.path.join(path,f"lut_{datestr}_companion{dau}km.nc"))

def save_l1b(l1b, par, noise):
    """Write selected L1b variables to the configured run directory.

    Parameters
    ----------
    l1b : xarray.Dataset
        Dataset containing simulated L1b variables and coordinates.
    par : drama.io.cfg.ConfigFile
        Configuration specifying variables, metadata, and output paths.
    noise : int or bool
        ``0`` writes noise-free products/intermediate data; ``1`` writes
        products with simulated noise.

    Returns
    -------
    None

    The function selects requested L1b products, applies output metadata and
    encoding, and writes NetCDF files.
    """
    
    # -- Attributes
    l1_variables    = getattr(par,'l1_variables')
    dau             = getattr(par,'dau')
    spec_run        = getattr(par,'spec_run')
    run_name        = getattr(par,'run_name')
    scenario        = getattr(par,'scenario')
    spec_samp       = getattr(par,'spec_samp')
    txpol           = getattr(par,'txpol')
    swell           = int(getattr(par,'swell'))
    spec_type_l1b   = getattr(par,'spec_type_doppler_backscatter'),
    spec_type_l1c   = getattr(par,'spec_type_imacs_cutoff'),
    k_l             = getattr(par,'k_l'),
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Simulated L1 Harmony product based on stereoid tools"
    
    # Set the output path
    run_dir = getattr(par,'run_dir')
    os.makedirs(run_dir, exist_ok=True)
    
    # Make folder for l1b/noiseless products
    if noise == 1:
        l1b_path = os.path.join(run_dir,'L1b')
        if not os.path.exists(l1b_path):
            os.makedirs(l1b_path)
    else:
        l1b_path = os.path.join(run_dir,'intermediate')
        if not os.path.exists(l1b_path):
            os.makedirs(l1b_path)
    
    # Filename pattern for output generated by this run
    if noise == 1:
        pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    else:
        pattern = f'nonoise_{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
        
    # Rename bist_ang to phi_s
    # The PSD defines all angles according to a right-handed convention
    # ie. HA, looking backwards, has a negative angle
    if 'phi_s' not in l1b.coords or 'phi_s' not in l1b:
        l1b['phi_s'] = -l1b['bist_ang']
        l1b = l1b.set_coords('phi_s')
       
    # -- Prepare datasets
    # NRCS dataset
    if 'NRCS' in l1_variables:
        vars_to_keep = ["nrcs", "std_nrcs", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        nrcs_out = l1b[list_to_keep]
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in list_to_keep
            }
        nrcs_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        nrcs_out.to_netcdf(os.path.join(l1b_path,f'NRCS_{pattern}.nc'),encoding=encoding,engine='h5netcdf')
    
    # Dop dataset
    if 'GDC' in l1_variables:        
        vars_to_keep = ["dop", "xdop","std_dop", "wave_dop", "wave_xdop", "tsc_dop", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        dop_out = l1b[list_to_keep]
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in list_to_keep
            }
        dop_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        dop_out.to_netcdf(os.path.join(l1b_path,f'GDC_{pattern}.nc'),encoding=encoding,engine='h5netcdf')
    
    # COV dataset
    if 'COV' in l1_variables:        
        vars_to_keep = ["nrcs", "std_nrcs", "cov_r", "cov_i", "std_cov", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        cov_out = l1b[list_to_keep]
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in list_to_keep
            }
        cov_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        cov_out.to_netcdf(os.path.join(l1b_path,f'COV_{pattern}.nc'),encoding=encoding,engine='h5netcdf')    
        
    if noise == 1:
        print(f'Saved L1b data to {l1b_path}')
    else:
        print(f'Saved noise-free L1b data to {l1b_path}')
        
    # Intermediate variables
    # This can be expanded by supplying a list of which variables to save
    if getattr(par, 'save_intermediate_vars') and noise == 0:
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in l1b.data_vars
            }
        l1b.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        l1b.to_netcdf(os.path.join(l1b_path,f'intermediate_vars_{pattern}.nc'),encoding=encoding,engine='h5netcdf')
    
        print(f'Saved intermediate data to {l1b_path}')
        

def save_l1c(l1c, par):
    """Write selected L1c SAR-spectrum products to the run directory.

    Parameters
    ----------
    l1c : xarray.Dataset
        Dataset containing simulated co-spectra, cross-spectra, MACS, and
        cutoff fields.
    par : drama.io.cfg.ConfigFile
        Configuration specifying requested products, metadata, and output paths.

    Returns
    -------
    None

    The function selects requested L1c products, adds run metadata, and writes
    their NetCDF files.
    """
    
    # -- Attributes
    l1_variables    = getattr(par,'l1_variables')
    dau             = getattr(par,'dau')
    spec_run        = getattr(par,'spec_run')
    run_name        = getattr(par,'run_name')
    scenario        = getattr(par,'scenario')
    spec_samp       = getattr(par,'spec_samp')
    txpol           = getattr(par,'txpol')
    swell           = int(getattr(par,'swell'))
    spec_type_l1b   = getattr(par,'spec_type_doppler_backscatter'),
    spec_type_l1c   = getattr(par,'spec_type_imacs_cutoff'),
    k_l             = getattr(par,'k_l'),
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Simulated L1 Harmony product based on stereoid tools"

    # -- Set the output path
    run_dir = getattr(par,'run_dir')
    
    # Make folder for l1b products
    l1c_path = os.path.join(run_dir,'L1c')
    if not os.path.exists(l1c_path):
        os.makedirs(l1c_path)

    # Filename pattern for output generated by this run
    pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    
    # -- Prepare datasets
    # ICSM dataset
    if 'ICSM' in l1_variables:
        vars_to_keep = ["cospec_r", "crspec_r", "crspec_i", "Hs"]
        list_to_keep = [v for v in vars_to_keep if v in l1c]
        icsm_out = l1c[list_to_keep]
        
        compress_icsm = getattr(par,'compress_icsm',True)
        if compress_icsm == True:
            icsm_out = make_compressed_icsm(icsm_out)
            
            # Compute scale_factor and add_offset for integer packing
            encoding={}
            for var in ["cospec_r", "crspec_r", "crspec_i"]:
                data = icsm_out[var].values
                data_min = np.nanmin(data)
                data_max = np.nanmax(data)
                scale_factor = (data_max - data_min) / (2**16 - 1)
                add_offset = data_min + (data_max - data_min) / 2
                encoding[var] = {
                    "dtype": "int16",
                    "scale_factor": scale_factor,
                    "add_offset": add_offset,
                    "_FillValue": -32768,
                    "compression": "gzip",
                    "compression_opts": 6,
                    "shuffle": True
                }
                
        else:
            encoding = {
                v: {"dtype": "float16", "zlib": True, "complevel": 6}
                for v in list_to_keep
            }
        
        icsm_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        icsm_out.to_netcdf(os.path.join(l1c_path,f'ICSM_{pattern}.nc'), encoding=encoding, engine="h5netcdf")
        
        if getattr(par,'save_noise_free_icsm',False):
            vars_to_keep = ["cospec_r_nf", "crspec_r_nf", "crspec_i_nf", "Hs"]
            list_to_keep = [v for v in vars_to_keep if v in l1c]
            icsm_nf_out = l1c[list_to_keep]
            icsm_nf_out = make_compressed_icsm(icsm_nf_out)
            
            icsm_nf_out = icsm_nf_out.rename({'cospec_r_nf':'cospec_r'})
            icsm_nf_out = icsm_nf_out.rename({'crspec_r_nf':'crspec_r'})
            icsm_nf_out = icsm_nf_out.rename({'crspec_i_nf':'crspec_i'})
            
            # Compute scale_factor and add_offset for integer packing
            encoding={}
            for var in ["cospec_r", "crspec_r", "crspec_i"]:
                data = icsm_nf_out[var].values
                data_min = np.nanmin(data)
                data_max = np.nanmax(data)
                scale_factor = (data_max - data_min) / (2**16 - 1)
                add_offset = data_min + (data_max - data_min) / 2
                encoding[var] = {
                    "dtype": "int16",
                    "scale_factor": scale_factor,
                    "add_offset": add_offset,
                    "_FillValue": -32768,
                    "compression": "gzip",
                    "compression_opts": 6,
                    "shuffle": True
                }
                
            icsm_nf_out.attrs = dict(
                dau=dau,
                spec_run=spec_run,
                spec_samp=spec_samp,
                txpol=txpol,
                swell=swell,
                spec_type_l1b=spec_type_l1b,
                spec_type_l1c=spec_type_l1c,
                run_name=run_name,
                scenario=scenario,
                created_time=created_time,
                description=description,
                noise=1)
            icsm_nf_out.to_netcdf(os.path.join(l1c_path,f'ICSM_noise_free_{pattern}.nc'), encoding=encoding, engine="h5netcdf")

    # MACS dataset
    if 'MACS' in l1_variables:
        vars_to_keep = ["rmacs", "imacs", "Hs"]
        list_to_keep = [v for v in vars_to_keep if v in l1c]
        macs_out = l1c[list_to_keep]
        macs_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in list_to_keep
        }
        macs_out.to_netcdf(os.path.join(l1c_path,f'MACS_{pattern}.nc'), encoding=encoding, engine="h5netcdf")

    # Cut-off dataset
    if 'cutoff' in l1_variables: 
        vars_to_keep = ["cutoff", "Hs"]
        list_to_keep = [v for v in vars_to_keep if v in l1c]
        cutoff_out = l1c[list_to_keep]
        cutoff_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in list_to_keep
        }        
        cutoff_out.to_netcdf(os.path.join(l1c_path,f'cut_off_{pattern}.nc'), encoding=encoding, engine="h5netcdf")
    
    print(f'Saved L1c data to {l1c_path}')


def save_L2(data_out: dict, par):
    """Write retrieved wind/current fields and optional residuals as L2 NetCDF.

    Parameters
    ----------
    data_out : dict
        L2 retrieval arrays, geolocation, run metadata, and any residual or
        polarization-decomposition fields.
    par : drama.io.cfg.ConfigFile
        Inversion configuration containing output directory and save options.

    Returns
    -------
    None

    The function assembles the retrieval dictionary into an xarray dataset and
    writes the run's L2 product under its ``L2`` directory.
    """
    
    # -- Set the output path
    run_dir = getattr(par,'run_dir')
    
    # Make folder for l1b products
    l2_dir = os.path.join(run_dir,'L2')
    if not os.path.exists(l2_dir):
        os.makedirs(l2_dir)

    # -- Coordinates
    grg             = data_out['grg']
    az              = data_out['az']
    lat             = data_out['latitude']
    lon             = data_out['longitude']
    phi_r           = data_out['phi_r']

    # -- Attributes
    dau             = getattr(par,'dau')
    scenario        = data_out['scenario']
    spec_run        = data_out['spec_run']
    run_name        = getattr(par,'run_name')
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Simulated L2 Harmony product based on stereoid tools"

    l2_out = xr.Dataset(  
        data_vars={
            'wnd_u': (('az','grg'),data_out['wnd_u']),
            'wnd_v': (('az','grg'),data_out['wnd_v']),
            'tsc_u': (('az','grg'),data_out['tsc_u']),
            'tsc_v': (('az','grg'),data_out['tsc_v']),
            'vorticity': (('az','grg'),data_out['vort']),
            'divergence': (('az','grg'),data_out['div']),
            'j1a': (('az','grg'),data_out['j1a']),
            'j1b': (('az','grg'),data_out['j1b']),
            'j1c': (('az','grg'),data_out['j1c']),
            'j1d0': (('az','grg'),data_out['j1d0']),
        },
        coords={
            "az": az, 
            "grg": grg, 
            "latitude":(("az","grg"),lat), 
            "longitude":(("az","grg"),lon), 
            "phi_r":(("az","grg"),phi_r), 
        },
        attrs=dict(
            dau=dau,
            run_name=run_name,
            wind_type=data_out.get('wind_type', 'U10S'),
            created_time=created_time,
            description=description,
        )
    )
    
    # if getattr(par,'pol') == 'dual':
    #     l2_out['err_flag'] = (('az','grg'), data_out['err_flag'])
        
    if getattr(par,'save_residuals'):
        l2_res = xr.Dataset(  
            data_vars={
                'u0_err': (('az','grg'), data_out['u0_err']),
                'v0_err': (('az','grg'), data_out['v0_err']),
                'nrcs_err': (('az','grg','sat'), data_out['nrcs_err']),
                'dop_err': (('az','grg','sat'), data_out['dop_err']),
                'macs_err': (('az','grg','sat'), data_out['macs_err']),
                'coff_err': (('az','grg','sat'), data_out['coff_err']),
                'wave_dop': (('az','grg','sat'), data_out['wave_dop'])
            },
            coords={
                "az": az, 
                "grg": grg, 
                "sat": ['S1','HA','HB']
            }
        )
        
        l2_out['u0_err']    = l2_res['u0_err']
        l2_out['v0_err']    = l2_res['v0_err']
        l2_out['nrcs_err']  = l2_res['nrcs_err']
        l2_out['dop_err']   = l2_res['dop_err']
        l2_out['macs_err']  = l2_res['macs_err']
        l2_out['coff_err']  = l2_res['coff_err']
        l2_out['wave_dop']  = l2_res['wave_dop']

    if getattr(par,'pol') == 'dual':
        decomp = xr.Dataset(
            data_vars={
                'nrcs_bragg': (('az', 'grg', 'sat'), data_out['nrcs_MM_r']),
                'nrcs_s': (('az', 'grg', 'sat'), data_out['nrcs_s']),
                'nrcs_Mm': (('az', 'grg', 'sat'), data_out['nrcs_Mm']),
                'wave_dop_dp': (('az', 'grg', 'sat'), data_out['wave_dop_dp']),
            },
            coords={
                "az": az, 
                "grg": grg, 
                "sat": ['S1','HA','HB']
            }
        )
        l2_out['nrcs_bragg']    = decomp['nrcs_bragg']
        l2_out['nrcs_s']        = decomp['nrcs_s']
        l2_out['nrcs_Mm']       = decomp['nrcs_Mm']
        l2_out['wave_dop_dp']   = decomp['wave_dop_dp']

    # Filename pattern for output generated by this run
    pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    path_out = os.path.join(l2_dir,f'L2_{pattern}.nc')
    l2_out.to_netcdf(path_out)
    print(f'Saved L2 data to {path_out}')
     
    return

def make_compressed_icsm(icsm):
    """Reduce the storage size of an ICSM (SAR spectra) dataset.

    Parameters
    ----------
    icsm : xarray.Dataset
        SAR co- and cross-spectra on ``(az, grg, sat, pol, kx, ky)``.

    Returns
    -------
    xarray.Dataset
        Dataset restricted to ``kx >= 0``, which loses no information because
        the spectra are conjugate-symmetric, with spectral variables rounded to
        three significant digits.
    """

    # Reduce the size of the ICSM product
    
    # Drop the negative half of the kx domain
    icsm = icsm.where(icsm['kx']>=0,drop=True)
    
    # Quantize to a certain number of significant digits
    vars = ["cospec_r","crspec_r","crspec_i","cospec_r_nf","crspec_r_nf","crspec_i_nf"]
    vars_in_ds = [v for v in vars if v in icsm]
    for var in vars_in_ds:
        icsm[var] = (('az','grg','sat','pol','kx','ky'), quantize_significant(icsm[var].values,sig=3))
    
    return icsm
    
def quantize_significant(x, sig=3):
    """Quantize array `x` to `sig` significant digits (relative precision)."""
    x = np.asarray(x)
    out = np.zeros_like(x)

    # Keep sign, work on magnitude
    sign = np.sign(x)
    mag = np.abs(x)

    # Avoid log10(0) problems
    nonzero = mag > 0
    if np.any(nonzero):
        exp = np.floor(np.log10(mag[nonzero]))
        factor = 10.0 ** (sig - 1 - exp)
        out[nonzero] = sign[nonzero] * np.round(mag[nonzero] * factor) / factor

    return out

def _format_cfg_value(value, name):
    """Format a value as text that ``drama.io.cfg.ConfigFile`` can read back.

    Parameters
    ----------
    value : object
        Value to format: None, bool, number, string, path, or a 1-D or two-row
        list, tuple or array.
    name : str
        Parameter name, used in error messages.

    Returns
    -------
    str
        Text representation of ``value``.

    Raises
    ------
    TypeError
        If the type, or the element type of an array, is not supported.
    ValueError
        If a string contains unsupported characters or an array is empty or has
        an unsupported shape.
    """
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, np.ndarray):
        if value.ndim > 2:
            raise TypeError(
                f"Cannot write {name}: arrays with more than 2 dimensions are unsupported."
            )
        value = value.tolist()

    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        if not re.fullmatch(r"[ \w\s\\:.,/'\-\[\]]+", value):
            raise ValueError(
                f"Cannot write {name}: string contains characters unsupported by ConfigFile."
            )
        return value
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"Cannot write {name}: empty arrays are unsupported by ConfigFile.")
        if all(isinstance(item, str) for item in value):
            for item in value:
                if (
                    not re.fullmatch(r"[ \w\s\\:.,/'\-\[\]]+", item)
                    or "," in item
                    or "'" in item
                ):
                    raise ValueError(f"Cannot write {name}: unsupported character in string array value.")
            return "[" + ",".join(f"'{item}'" for item in value) + "]"
        if all(isinstance(item, (list, tuple)) for item in value):
            if len(value) != 2 or any(not row for row in value):
                raise ValueError(
                    f"Cannot write {name}: ConfigFile only supports 2-row numeric arrays."
                )
            if any(
                not all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in row)
                for row in value
            ):
                raise TypeError(f"Cannot write {name}: 2D arrays must contain numeric values.")
            return "[" + ",".join(
                "[" + ",".join(repr(item) for item in row) + "]" for row in value
            ) + "]"
        if all(isinstance(item, bool) for item in value):
            return "[" + ",".join("True" if item else "False" for item in value) + "]"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
            return "[" + ",".join(repr(item) for item in value) + "]"

    raise TypeError(
        f"Cannot write {name}: unsupported config value type {type(value).__name__}."
    )


def save_config(par, filename=None):
    """Save a forward-model configuration alongside its run outputs.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Configuration used for the forward-model run.
    filename : str or os.PathLike, optional
        Destination path. Defaults to ``<par.run_dir>/cfg/fwd_params.cfg``.

    The configured mission file is copied to the same directory as
    ``mission_config.cfg``.
    """
    if filename is None:
        run_dir = getattr(par, "run_dir", None)
        if run_dir is None:
            raise ValueError("par.run_dir must be set when filename is not provided.")
        filename = os.path.join(run_dir, "cfg", "fwd_params.cfg")

    filename = os.fspath(filename)
    config_dir = os.path.dirname(os.path.abspath(filename))
    mission_config = getattr(par, "mission_config_file", None)
    if mission_config is None:
        raise ValueError("par.mission_config_file must be set to save the mission config.")
    mission_config = os.fspath(mission_config)
    mission_copy = os.path.join(config_dir, 'mission_config.cfg')
    if os.path.realpath(mission_copy) == os.path.realpath(filename):
        raise ValueError("Mission config and forward config would have the same output path.")

    os.makedirs(config_dir, exist_ok=True)
    if os.path.realpath(mission_config) != os.path.realpath(mission_copy):
        shutil.copy2(mission_config, mission_copy)

    with open(filename, "w") as config_file:
        for section in par.sections:
            if section is par:
                section_config = par
            else:
                config_file.write(f"[{section}]\n")
                section_config = getattr(par, section)

            for name in section_config.elements:
                value = getattr(section_config, name)
                config_file.write(f"{name} = {_format_cfg_value(value, name)}\n")
            config_file.write("\n")
