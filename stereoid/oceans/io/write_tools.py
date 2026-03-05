import os
import re
import sys
import datetime
import logging
import netCDF4
import numpy as np
import xarray as xr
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
    
    txpol           = getattr(par,'txpol')
    dau             = getattr(par,'dau')
    lambda_min      = getattr(par,'lambda_min')
    lambda_max      = getattr(par,'lambda_max')
    n_k             = getattr(par,'n_k')
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Look up tables for Harmony project build using stereoid tools"
    
    if 'NRCS' in var_out:
        vars_to_keep = ["nrcs","nrcs_bragg"]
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
            created_time=created_time,
            description=description)
        nrcs_out.to_netcdf(f'nrcs_{filename}')
        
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
            created_time=created_time,
            description=description)
        dop_out.to_netcdf(f'gdc_{filename}')
        
    if 'MACS' in var_out:
        vars_to_keep = ["MACS"]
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
            created_time=created_time,
            description=description)
        macs_out.to_netcdf(f'macs_{filename}')
        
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
            created_time=created_time,
            description=description)
        cutoff_out.to_netcdf(f'cutoff_{filename}')

def save_lut_old(filename: str, dic: dict, dic_dim: dict, list_var: list):
    # : fetch: float, incidence: np.array):
    _path, _bn = os.path.split(filename)
    for phyvar in list_var:
        _filename = os.path.join(_path, f"{phyvar}_{_bn}")
        try:
            os.remove(_filename)
        except OSError:
            pass
        if phyvar == 'nrcs':
            _shp = dic['nrcs']['HB']['M'].shape
            unit = 'Linear'
            long_name = 'Backscatter for satellite'
        elif phyvar == 'dop':
            _shp = dic['dop']['HB']['M'].shape
            unit = 'Hz'
            long_name = 'Doppler for satellite'
        elif phyvar == 'imacs':
            _shp = dic['imacs']['HB']['M'].shape
            unit = ''
            long_name = 'imacs'
        elif phyvar == 'cut_off':
            _shp = dic['cut_off']['HB']['M'].shape
            unit = ''
            long_name = 'Cut-Off'
        else:
            unit = ''
            long_name = phyvar
        handler = netCDF4.Dataset(_filename, 'w')
        handler.createDimension(DIM_INCIDENCE, _shp[1])
        handler.createDimension(DIM_DIRECTION, _shp[0])
        handler.createDimension(DIM_1, 1)

        for sat in dic[phyvar].keys():
            if sat == "incidence":
                continue
            for pol in dic[phyvar][sat].keys():
                _name = f"{phyvar}_{sat}_{pol}"
                if phyvar == 'imacs':
                    _tmp = handler.createVariable(f'real_{_name[1:]}', 'f4',
                                                  (DIM_DIRECTION, DIM_INCIDENCE))
                    _tmp.unit = unit
                    _tmp.long_name = f"Real {long_name} {sat} with polarization {pol}"
                    _tmp[:] = np.real(dic[phyvar][sat][pol])
                    _tmp = handler.createVariable(f'imag_{_name[1:]}', 'f4',
                                                  (DIM_DIRECTION, DIM_INCIDENCE))
                    _tmp.unit = unit
                    _tmp.long_name = f"Imaginary {long_name} {sat} with polarization {pol}"
                    _tmp[:] = np.imag(dic[phyvar][sat][pol])
                else:

                    _tmp = handler.createVariable(_name, 'f4',
                                                  (DIM_DIRECTION, DIM_INCIDENCE))
                    _tmp.unit = unit
                    _tmp.long_name = f"{long_name} {sat} with polarization {pol}"
                    _tmp[:] = dic[phyvar][sat][pol]
        list_dim = ['incidence', 'wind_direction', 'wind_norm', 'fetch',
                    'wave_age']
        dicattr = set_attributes()
        for key in list_dim:
            _tmp = handler.createVariable(key, dicattr[key]['type'],
                                          dicattr[key]['dimension'])
            _tmp.unit = dicattr[key]['unit']
            _tmp.long_name = dicattr[key]['unit']
            try:
                _tmp[:] = dic_dim[key]
            except:
                msg = f'Wrong dimension with {key}, {len(dic_dim[key]):03d}'
                logger.debug(msg)
        handler.created_time = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
        handler.description = "Look up tables for Harmony project build using stereoid tools"

        handler.close()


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


def aggregate_luts_iwa(_pat: str, pattern, path: str, global_attr = None):
    _file = _pat.rstrip('_')
    ofile = os.path.join(path, f'{_file}.nc')
    try:
        os.remove(ofile)
    except OSError:
        pass
    pattern = _pat + pattern
    listfile, listwind, listiwa = search_file(pattern, path, 'iwa')
    print(ofile, listfile)
    _tmpdic = {}
    dicdim = {}
    listdim = ['incidence','wind_direction','wind_norm','wave_age']
    setlistwind = sorted(list(set(listwind)))
    setlistiwa = sorted(list(set(listiwa)))

    for i, wind in enumerate(setlistwind):
        for j, iwa in enumerate(setlistiwa):
            _ind = np.where((listwind == wind) & (listiwa == iwa))
            filename = listfile[_ind][0]
            handler = netCDF4.Dataset(os.path.join(path, filename), 'r')
            if i == 0 and j == 0:
                metadata = {}
                listkey = list(handler.variables.keys())
                for attrname in handler.ncattrs():
                    metadata[attrname] = getattr(handler, attrname)
                for ndim in listdim:
                    _var = np.ma.array(handler[ndim][:])
                    dicdim[ndim] = _var
                _shape = ((len(setlistwind), len(dicdim['wind_direction']),
                           len(dicdim['incidence']), len(setlistiwa)))
            for key in handler.variables.keys():
                _var = np.ma.array(handler[key][:])
                if i == 0 and j == 0:
                    _tmpdic[key] = {}
                    if key in listdim:
                        if _var.shape[0] > 1:
                            _tmpdic[key]['array'] = _var
                            _tmpdic[key]['mask'] = np.full(_var.shape, False)
                        else:
                            _tmpdic[key]['array'] = []
                            _tmpdic[key]['mask'] = []
                    if len(_var.shape) == 2:
                        _tmpdic[key]['array'] = np.full(_shape, np.nan)
                        _tmpdic[key]['mask'] = np.full(_shape, False)

                    for attrname in handler[key].ncattrs():
                        _tmpdic[key][attrname] = getattr(handler[key], attrname)
                _mask = np.ma.getmaskarray(_var)
                _var = np.ma.masked_where((_mask | np.isnan(_var)), _var)
                if any(item in key for item in ('dop','nrcs','macs','cut_off')):
                    _tmpdic[key]['array'][i, :, :, j] = _var
                    _tmpdic[key]['mask'][i, :, :, j] = _mask
                else:
                    if (key == 'wind_norm' and j == 0) or (key == 'wave_age' and i == 0):
                        _tmpdic[key]['array'].append(_var)
                        _tmpdic[key]['mask'].append(_mask)
            handler.close()
    # _tmpdic['wind_norm']['array'] = np.array(setlistwind, dtype='float')
    # _tmpdic['wave_age']['array'] = np.array(setlistiwa, dtype='float')
    ddict = {}
    for key in listkey:
        if key == 'fetch':
            continue
        ddict[key] = {}
        ddict[key]['_FillValue'] = FILL_VALUE
        if key in listdim:
            if key in ('incidence', 'wind_direction'):
                ddict[key]['array'] = _tmpdic[key]["array"]
            else:
                ddict[key]['array'] = np.stack(_tmpdic[key]["array"])
        else:
            ddict[key]['array'] = _tmpdic[key]["array"]
            ddict[key]['array'][np.isnan(ddict[key]['array'])] = FILL_VALUE
        for attrname in _tmpdic[key].keys():
            if attrname == 'array' or attrname == 'mask':
                continue
            ddict[key][attrname] = _tmpdic[key][attrname]
    ofid = netCDF4.Dataset(ofile, 'w')
    for key in listdim:
        _tmp = ofid.createDimension(key, len(ddict[key]['array']))
    for key, value in metadata.items():
        setattr(ofid, key, value)
    for key in ddict.keys():
        _var = ddict[key]['array']
        _shape = _var.shape
        if key in listdim:
            odim = (key, )
        else:
            odim = ('wind_norm','wind_direction','incidence','wave_age')
        if '_FillValue' in ddict[key].keys():
            fv = ddict[key]['_FillValue']
        else:
            fv = False
        _tmp = ofid.createVariable(key, _var.dtype, odim, fill_value=fv)
        for k, v in ddict[key].items():
            if k != 'array' and k != '_FillValue':
                setattr(_tmp, k, v)
        _tmp[:] = _var
    if global_attr is not None:
        set_global_attributes(ofid, list_params_lut, global_attr)
    ofid.close()

def save_l1b(l1b, par, noise):
    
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
    fetch           = getattr(par,'fetch'),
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
       
    # -- Prepare datasets
    # NRCS dataset
    if 'NRCS' in l1_variables:
        vars_to_keep = ["nrcs", "std_nrcs", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        nrcs_out = l1b[list_to_keep]
        nrcs_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        nrcs_out.to_netcdf(os.path.join(l1b_path,f'NRCS_{pattern}.nc'))
    
    # Dop dataset
    if 'GDC' in l1_variables:        
        vars_to_keep = ["dop", "std_dop", "wave_dop", "tsc_dop", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        dop_out = l1b[list_to_keep]
        dop_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        dop_out.to_netcdf(os.path.join(l1b_path,f'GDC_{pattern}.nc'))
    
    # COV dataset
    if 'COV' in l1_variables:        
        vars_to_keep = ["nrcs", "cov_r", "cov_i", "cov_std", "q", "fetch"]
        list_to_keep = [v for v in vars_to_keep if v in l1b]
        cov_out = l1b[list_to_keep]
        cov_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        cov_out.to_netcdf(os.path.join(l1b_path,f'COV_{pattern}.nc'))    
        
    if noise == 1:
        print(f'Saved L1b data to {l1b_path}')
    else:
        print(f'Saved noise-free L1b data to {l1b_path}')
        
    # Intermediate variables
    # This can be expanded by supplying a list of which variables to save
    if getattr(par, 'save_intermediate_vars') and noise == 0:
        l1b.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=noise)
        l1b.to_netcdf(os.path.join(l1b_path,f'intermediate_vars_{pattern}.nc'))
    
        print(f'Saved intermediate data to {l1b_path}')
        

def save_l1c(l1c, par):
    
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
    fetch           = getattr(par,'fetch'),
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
        # vars_to_keep = ["cospec_r", "cospec_i", "crspec_r", "crspec_i", "Hs"]
        vars_to_keep = ["cospec_r", "crspec_r", "crspec_i", "Hs"]
        list_to_keep = [v for v in vars_to_keep if v in l1c]
        icsm_out = l1c[list_to_keep]
        encoding = {
            v: {"dtype": "float32", "zlib": True, "complevel": 6}
            for v in ["cospec_r", "crspec_r", "crspec_i"]
        }
        icsm_out.attrs = dict(
            dau=dau,
            spec_run=spec_run,
            spec_samp=spec_samp,
            txpol=txpol,
            swell=swell,
            spec_type_l1b=spec_type_l1b,
            spec_type_l1c=spec_type_l1c,
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        icsm_out.to_netcdf(os.path.join(l1c_path,f'ICSM_{pattern}.nc'),encoding=encoding)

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
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        macs_out.to_netcdf(os.path.join(l1c_path,f'MACS_{pattern}.nc'))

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
            fetch=fetch,
            run_name=run_name,
            scenario=scenario,
            created_time=created_time,
            description=description,
            noise=1)
        cutoff_out.to_netcdf(os.path.join(l1c_path,f'cut_off_{pattern}.nc'))
    
    print(f'Saved L1c data to {l1c_path}')


def save_L2(data_out: dict, par):
    
    # -- Set the output path
    run_dir = getattr(par,'run_dir')
    
    # Make folder for l1b products
    l2_dir = os.path.join(run_dir,'L2')
    if not os.path.exists(l2_dir):
        os.makedirs(l2_dir)

    # -- Coordinates
    grg             = data_out['grg']
    az              = data_out['az']
    lat             = data_out['latitude'] # Downsampled from original lat
    lon             = data_out['longitude'] # Downsampled from original lon
    # inc             = data_out['inc']
    # bist_ang        = data_out['bist_ang']

    # -- Attributes
    dau             = getattr(par,'dau')
    scenario        = data_out['scenario']
    spec_run        = data_out['spec_run']
    run_name        = getattr(par,'run_name')
    # scenario        = getattr(par,'scenario')
    # spec_samp       = getattr(par,'spec_samp')
    # txpol           = getattr(par,'txpol')
    # swell           = int(getattr(par,'swell'))
    # spec_type       = getattr(par,'spec_type_imacs_cutoff'),
    # fetch           = getattr(par,'fetch'),
    # k_l             = getattr(par,'k_l'),
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Simulated L2 Harmony product based on stereoid tools"

    l2_out = xr.Dataset(  data_vars={
                                'wnd_u': (('az','grg'),data_out['wnd_u']),
                                'wnd_v': (('az','grg'),data_out['wnd_v']),
                                'tsc_u': (('az','grg'),data_out['tsc_u']),
                                'tsc_v': (('az','grg'),data_out['tsc_v']),
                                'tsc_u_no_wnd': (('az','grg'),data_out['tsc_u_no_wnd']),
                                'tsc_v_no_wnd': (('az','grg'),data_out['tsc_v_no_wnd']),
                                # 'j1a': (('az','grg'),data_out['j1a']),
                                # 'j1b': (('az','grg'),data_out['j1b']),
                                # 'j1d0': (('az','grg'),data_out['j1d0']),
                                },
                            coords={
                                "az": az, 
                                "grg": grg, 
                                "latitude":(("az","grg"),lat), 
                                "longitude":(("az","grg"),lon), 
                                # "inc":(("grg","sat"),inc),
                                # "bist_ang":(("grg","sat"),bist_ang)
                                },
                            attrs=dict(
                                dau=dau,
                                # spec_run=spec_run,
                                # spec_samp=spec_samp,
                                # txpol=txpol,
                                # swell=swell,
                                # spec_type=spec_type,
                                # fetch=fetch,
                                run_name=run_name,
                                # scenario=scenario,
                                created_time=created_time,
                                description=description,
                            )
    )

    # Filename pattern for output generated by this run
    pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    path_out = os.path.join(l2_dir,f'L2_{pattern}.nc')
    l2_out.to_netcdf(path_out)
    print(f'Saved L2 data to {path_out}')
    
    # Save residuals
    if 'nrcs_res' in data_out:
        ndims = data_out['nrcs_res'].ndim
        if ndims == 4:
            dims = ('az','grg','sat','pol')
        else:
            dims = ('az','grg','sat')
        
        description = "Simulated L1 Harmony residuals based on stereoid tools"
        res_out = xr.Dataset(   data_vars={
                                    'u0_res': (('az','grg'), data_out['u0_res']),
                                    'v0_res': (('az','grg'), data_out['v0_res']),
                                    'nrcs_res': (dims, data_out['nrcs_res']),
                                    'imacs_res': (('az','grg','sat'), data_out['imacs_res']),
                                },
                                coords={
                                    "az": az, 
                                    "grg": grg,
                                    "sat": ['S1', 'HA', 'HB'], 
                                    "pol": ['m', 'M'], 
                                    "latitude": (("az","grg"),lat), 
                                    "longitude": (("az","grg"),lon),
                                },
                                attrs=dict(
                                    dau=dau,
                                    run_name=run_name,
                                    created_time=created_time,
                                    description=description,
                                )
        )
        # Filename pattern for output generated by this run
        pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
        path_out = os.path.join(l2_dir,f'L1_residuals_{pattern}.nc')
        res_out.to_netcdf(path_out)
        print(f'Saved residual data to {path_out}')
     
    return
