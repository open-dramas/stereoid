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


def save_lut(filename: str, dic: dict, dic_dim: dict, list_var: list):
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


def aggregate_luts_fetch(_pat: str, _pattern: str, path: str):

    ofile = os.path.join(path, f'{_pat}.nc')
    try:
        os.remove(ofile)
    except OSError:
        pass

    pattern = _pattern
    listfile, listwind, listfetch = search_file(pattern, path, "fetch")

    _tmpdic = {}
    first = True
    if not listfile.size:
        logger.error(f'no file {pattern} found in {path}')
        sys.exit(1)
    for filename in listfile:
        handler = netCDF4.Dataset(os.path.join(path, filename), 'r')
        for key in handler.variables.keys():
            if first:
                _tmpdic[key] = {}
                _tmpdic[key]['array'] = []
                _tmpdic[key]['mask'] = []
            _var = np.ma.array(handler[key][:])
            if "dop" in key or "nrcs" in key:
                _shape = np.shape(_var)
            _mask = np.ma.getmaskarray(_var)
            _var = np.ma.masked_where((_mask | np.isnan(_var)), _var)
            _tmpdic[key]['array'].append(_var)
            _tmpdic[key]['mask'].append(_mask)
        if first:
            for attrname in handler[key].ncattrs():
                _tmpdic[key][attrname] = getattr(handler[key], attrname)
            metadata = {}
            for attrname in handler.ncattrs():
                metadata[attrname] = getattr(handler, attrname)
            listkey = list(handler.variables.keys())
        handler.close()
        first = False
    ddict = {}
    for key in listkey:
        ddict[key] = {}
        ddict[key]['_FillValue'] = FILL_VALUE
        ddict[key]['array'] = np.stack(_tmpdic[key]["array"])
        ddict[key]['array'][np.isnan(ddict[key]['array'])] = FILL_VALUE
        for attrname in _tmpdic[key].keys():
            if attrname == 'array' or attrname == 'mask':
                continue
            ddict[key][attrname] = _tmpdic[key][attrname]
    for key in ("incidence", "wind_direction"):
        ddict[key]["array"] = _tmpdic[key]["array"][0]
    ofid = netCDF4.Dataset(ofile, 'w')
    for key, value in metadata.items():
        setattr(ofid, key, value)
    for key in ddict.keys():
        _var = ddict[key]['array']
        if len(_var.shape) == 1 or _var.shape[1] == 1:
            if _var.shape[0] == _shape[1]:
                odim = ('incidence',)
            elif _var.shape[0] == _shape[0]:
                odim = ('direction',)
            elif _var.shape[0] == len(listfile):
                odim = ('wind_fetch')
        else:
            odim = ('wind_fetch', 'direction', 'incidence')
        if '_FillValue' in ddict[key].keys():
            fv = ddict[key]['_FillValue']
        else:
            fv = False
        _tmp = ofid.createVariable(key, _var.dtype, odim, fill_value=fv)
        for k, v in ddict[key].items():
            if k != 'array' and k != '_FillValue':
                setattr(_tmp, k, v)
        if _shape[1] == 1:
            _tmp[:] = _var[:, 0]
        else:
            _tmp[:] = _var
    ofid.close()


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
    
       
    # -- Prepare datasets
    # NRCS dataset        
    vars_to_keep = ["nrcs", "std_nrs", "q"]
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
        noise=noise
        )
    
    # Dop dataset        
    vars_to_keep = ["dop", "std_dop", "wave_dop", "tsc_dop", "q"]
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
        noise=noise
        )
    
    # COV dataset        
    vars_to_keep = ["cov_r", "cov_i", "q"]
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
        noise=noise
        )

    # -- Save data
    # Set the output path
    main_out = getattr(par,'main_out')
    os.makedirs(main_out, exist_ok=True)
    
    # Make folder for l1b/noiseless products
    if noise == 1:
        l1b_out = os.path.join(main_out,'L1b')
        if not os.path.exists(l1b_out):
            os.makedirs(l1b_out)
    else:
        l1b_out = os.path.join(main_out,'intermediate')
        if not os.path.exists(l1b_out):
            os.makedirs(l1b_out)
    
    # Filename pattern for output generated by this run
    if noise == 1:
        pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    else:
        pattern = f'nonoise_{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    
    # Save
    nrcs_out.to_netcdf(os.path.join(l1b_out,f'NRCS_{pattern}.nc'))
    dop_out.to_netcdf(os.path.join(l1b_out,f'GDC_{pattern}.nc'))
    cov_out.to_netcdf(os.path.join(l1b_out,f'COV_{pattern}.nc'))    
    
    if noise == 1:
        print(f'Saved L1b data to {l1b_out}')
    else:
        print(f'Saved noise-free L1b data to {l1b_out}')
        
    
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
        noise=noise
        )
        l1b.to_netcdf(os.path.join(l1b_out,f'intermediate_vars_{pattern}.nc'))
    
        print(f'Saved intermediate data to {l1b_out}')
        

def save_l1b_old(data_out: dict, par, noise):
    
    # -- Set the output path
    main_out = getattr(par,'main_out')
    
    # Make folder for l1b/noiseless products
    if noise == 1:
        l1b_out = os.path.join(main_out,'L1b')
        if not os.path.exists(l1b_out):
            os.makedirs(l1b_out)
    else:
        l1b_out = os.path.join(main_out,'noiseless')
        if not os.path.exists(l1b_out):
            os.makedirs(l1b_out)

    # -- Coordinates
    l1_res          = getattr(par,'l1_resolution')
    sizeaz          = getattr(par,'sizeaz')
    sizer           = getattr(par,'sizer')
    grg             = np.arange(sizer[0],sizer[1],l1_res)
    az              = np.arange(sizeaz[0],sizeaz[1],l1_res)
    lat             = data_out['model']['lat']
    lon             = data_out['model']['lon']
    inc             = data_out['inc']
    bist_ang        = data_out['bist_ang']

    # -- Attributes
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

    # -- L1b products
    # NRCS - Normalized Radar Cross-Section
    nrcs = np.stack([np.stack([data_out['nrcs']['S1']['H'],
                               data_out['nrcs']['HA']['m'],
                               data_out['nrcs']['HB']['m']],axis=2),
                     np.stack([data_out['nrcs']['S1']['V'],
                               data_out['nrcs']['HA']['M'],
                               data_out['nrcs']['HB']['M']],axis=2)],
                     axis=3)

    
    nrcs_out = xr.DataArray(nrcs,
                            dims=('az','grg','sat','pol'), 
                            coords={
                                "az":az, 
                                "grg":grg, 
                                "lat":(("az","grg"),lat), 
                                "lon":(("az","grg"),lon), 
                                "sat":['S1','HA','HB'],
                                "pol":['m','M'],
                                "inc":(("grg","sat"),inc),
                                "bist_ang":(("grg","sat"),bist_ang)
                                },
                            attrs=dict(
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
                                noise=noise
                            )
    )
    nrcs_out = nrcs_out.rename('nrcs')
    nrcs_out = nrcs_out.to_dataset(promote_attrs=True)
    nrcs_out = nrcs_out.assign({'q': (('az','grg'), data_out['q'])})
    
    if noise == 1:
        nrcs_out = nrcs_out.assign({'nrcs_std': (('az','grg','sat','pol'), data_out['nrcs_std'])})
        
    
    # COV - NRCS Covariance matrices
    
    cov = np.stack([data_out['cov']['S1'],
                    data_out['cov']['HA'],
                    data_out['cov']['HB']],axis=2)
    
    cov_out  = xr.DataArray(cov,
                            dims=('az','grg','sat'), 
                            coords={
                                "az":az, 
                                "grg":grg, 
                                "lat":(("az","grg"),lat), 
                                "lon":(("az","grg"),lon), 
                                "sat":['S1','HA','HB']
                                },
                            attrs=dict(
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
                                noise=noise
                            )
    )
    cov_out = cov_out.rename('cov')
    cov_out = cov_out.to_dataset(promote_attrs=True)

    # GDC - Geophysical Doppler Centroids
    dop = np.stack([np.stack([data_out['dop']['S1']['H'],
                              data_out['dop']['HA']['m'],
                              data_out['dop']['HB']['m']],axis=2),
                    np.stack([data_out['dop']['S1']['V'],
                              data_out['dop']['HA']['M'],
                              data_out['dop']['HB']['M']],axis=2)],
                    axis=3)
    
    gdc_out  = xr.DataArray(dop,
                            dims=('az','grg','sat','pol'), 
                            coords={
                               "az":az, 
                                "grg":grg, 
                                "lat":(("az","grg"),lat), 
                                "lon":(("az","grg"),lon), 
                                "sat":['S1','HA','HB'],
                                "pol":['m','M'],
                                "inc":(("grg","sat"),inc),
                                "bist_ang":(("grg","sat"),bist_ang)},
                            attrs=dict(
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
                                noise=noise
                            )
    )
    gdc_out = gdc_out.rename('dop')
    gdc_out = gdc_out.to_dataset(promote_attrs=True)
    if noise == 1:
        gdc_out = gdc_out.assign({'dop_std': (('az','grg','sat','pol'), data_out['dop_std'])})

    # FIXME: USV product is missing
    # -- Save data
    # Filename pattern for output generated by this run
    if noise == 1:
        pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    else:
        pattern = f'nonoise_{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'

    # Save
    nrcs_out.to_netcdf(os.path.join(l1b_out,f'NRCS_{pattern}.nc'))
    # cov_out.to_netcdf(os.path.join(l1b_out,f'COV_{pattern}.nc'),auto_complex=True)
    gdc_out.to_netcdf(os.path.join(l1b_out,f'GDC_{pattern}.nc'))

    print(f'Saved L1b data to {l1b_out}')

    return

def save_l1c(data_out: dict, par, noise):
    
    # -- Set the output path
    main_out = getattr(par,'main_out')
    
    # Make folder for l1b products
    l1c_out = os.path.join(main_out,'L1c')
    if not os.path.exists(l1c_out):
        os.makedirs(l1c_out)

     # -- Coordinates
    grg             = data_out['grg']
    az              = data_out['az']
    k_grg           = data_out['wn']
    lat             = data_out['model']['latitude'] # Downsampled from original lat
    lon             = data_out['model']['longitude'] # Downsampled from original lon
    inc             = data_out['inc']
    bist_ang        = data_out['bist_ang']

    # -- Attributes
    dau             = getattr(par,'dau')
    spec_run        = getattr(par,'spec_run')
    run_name        = getattr(par,'run_name')
    scenario        = getattr(par,'scenario')
    spec_samp       = getattr(par,'spec_samp')
    txpol           = getattr(par,'txpol')
    swell           = int(getattr(par,'swell'))
    spec_type       = getattr(par,'spec_type_imacs_cutoff'),
    fetch           = getattr(par,'fetch'),
    k_l             = getattr(par,'k_l'),
    created_time    = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    description     = "Simulated L1 Harmony product based on stereoid tools"

    # -- L1c products
    # ICSM
    # FIXME: Dont understand current implementation of these spectra in the swb

    #cospec = np.stack([np.stack([data_out['cospectrum']['S1']['V'],data_out['cospectrum']['HA']['M'],data_out['cospectrum']['HB']['M']],axis=2),
                      # np.stack([data_out['cospectrum']['S1']['H'],data_out['cospectrum']['HA']['m'],data_out['cospectrum']['HB']['m']],axis=2)],
                      # axis=3)
    #xspec = data_out['cross-spectrum']['S1']['H']

    # MACS
    macs = np.stack([np.stack([data_out['imacs']['S1']['H'],
                               data_out['imacs']['HA']['m'],
                               data_out['imacs']['HB']['m']],axis=2),
                     np.stack([data_out['imacs']['S1']['V'],
                               data_out['imacs']['HA']['M'],
                               data_out['imacs']['HB']['M']],axis=2)],
                     axis=3)
    rmacs = np.real(macs)
    imacs = np.imag(macs)

    macs_out = xr.Dataset(  data_vars={
                                'rmacs': (('az','grg','sat','pol'),rmacs),
                                'imacs': (('az','grg','sat','pol'),imacs)},
                            coords={
                                "az":az, 
                                "grg":grg, 
                                "lat":(("az","grg"),lat), 
                                "lon":(("az","grg"),lon), 
                                "sat":['S1','HA','HB'], 
                                "pol":['m','M'],
                                "inc":(("grg","sat"),inc),
                                "bist_ang":(("grg","sat"),bist_ang)},
                            attrs=dict(
                                dau=dau,
                                spec_run=spec_run,
                                spec_samp=spec_samp,
                                txpol=txpol,
                                swell=swell,
                                spec_type=spec_type,
                                fetch=fetch,
                                run_name=run_name,
                                scenario=scenario,
                                created_time=created_time,
                                description=description,
                                noise=noise
                            )
    )

    cutoff = np.stack([np.stack([data_out['cut_off']['S1']['H'],
                                 data_out['cut_off']['HA']['m'],
                                 data_out['cut_off']['HB']['m']],axis=2),
                       np.stack([data_out['cut_off']['S1']['V'],
                                 data_out['cut_off']['HA']['M'],
                                 data_out['cut_off']['HB']['M']],axis=2)],
                       axis=3)

    cutoff_out   = xr.DataArray(cutoff,
                                dims=('az','grg','sat','pol'), 
                                coords={
                                    "az":az, 
                                    "grg":grg, 
                                    "lat":(("az","grg"),lat), 
                                    "lon":(("az","grg"),lon), 
                                    "sat":['S1','HA','HB'], 
                                    "pol":['m','M'],
                                    "inc":(("grg","sat"),inc),
                                    "bist_ang":(("grg","sat"),bist_ang)
                                    },
                                attrs=dict(
                                    dau=dau,
                                    spec_run=spec_run,
                                    spec_samp=spec_samp,
                                    txpol=txpol,
                                    swell=swell,
                                    spec_type=spec_type,
                                    fetch=fetch,
                                    run_name=run_name,
                                    scenario=scenario,
                                    created_time=created_time,
                                    description=description,
                                    noise=noise
                                )
    )
    cutoff_out = cutoff_out.rename('cut_off')
    cutoff_out = cutoff_out.to_dataset(promote_attrs=True)

    # -- Save data
    # Filename pattern for output generated by this run
    pattern = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    
    # Save
    macs_out.to_netcdf(os.path.join(l1c_out,f'MACS_{pattern}.nc'),auto_complex=True)
    cutoff_out.to_netcdf(os.path.join(l1c_out,f'cut_off_{pattern}.nc'))

    print(f'Saved L1c data to {l1c_out}')

    return

def save_scene(filename: str, list_var: list, dic: dict, global_attr = None):
    try:
        os.remove(filename)
    except OSError:
        pass
    _path, _bn = os.path.split(filename)
    secondary_variables = ('longitude', 'latitude', 'inc', 'bist_ang')
    dicattr = set_attributes()

    for phyvar in list_var:
        _filename = os.path.join(_path, f"{phyvar}_L1_{_bn}")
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
        # -------- # NOTE changed Owen ----------
        elif phyvar == 'q': 
            _shp = dic['q']['S1']['V'].shape
            unit = '-'
            long_name = 'fraction wave breaking'
        elif phyvar == 'nrcs_wb':
            _shp = dic['nrcs_wb']['S1']['V'].shape
            unit = 'linear'
            long_name = 'nrcs from wave breaking'
        elif phyvar == 'nrcs_specular':
            _shp = dic['nrcs_specular']['S1']['V'].shape
            unit = 'linear'
            long_name = 'nrcs from specular reflection'
        elif phyvar == 'nrcs_Bragg':
            _shp = dic['nrcs_Bragg']['S1']['V'].shape
            unit = 'linear'
            long_name = 'nrcs Bragg resonant scattering'
        elif phyvar == 'dop_wb': 
            _shp = dic['dop_wb']['S1']['V'].shape
            unit = 'Hz'
            long_name = 'Doppler from wave-breaking'
        elif phyvar == 'dop_specular':
            _shp = dic['dop_specular']['S1']['V'].shape
            unit = 'Hz'
            long_name = 'Doppler from specular reflection'
        elif phyvar == 'dop_Bragg':
            _shp = dic['dop_Bragg']['S1']['V'].shape
            unit = 'Hz'
            long_name = 'Doppler from Bragg resonant scattering'
        elif phyvar == 'dop_tsc':
            _shp = dic['dop_tsc']['S1']['V'].shape
            unit = 'Hz'
            long_name = 'Doppler from total surface current'
        # -------- # NOTE changed Owen ----------
        else:
            unit = ''
            long_name = phyvar
        handler = netCDF4.Dataset(_filename, 'w')
        # Create the dimensions
        handler.createDimension(DIM_AZ, _shp[0])
        handler.createDimension(DIM_GRG, _shp[1])
        handler.createDimension(DIM_1, 1)
        handler.createDimension(DIM_SAT, 3)
        handler.createDimension(DIM_POL, 2)
        # Create the corresponding coordinate variables
        az = handler.createVariable(DIM_AZ, "f4", DIM_AZ)
        az[:] = dic[DIM_AZ]
        grg = handler.createVariable(DIM_GRG, "f4", DIM_GRG)
        grg[:] = dic[DIM_GRG]
        sat = handler.createVariable(DIM_SAT, np.dtype("U2"), DIM_SAT)
        phyvar_keys = list(dic[phyvar].keys())
        if "incidence" in phyvar_keys:
            phyvar_keys.remove("incidence")
        sat[:] = np.array(phyvar_keys, np.dtype("U2"))
        # breakpoint()
        pol = handler.createVariable(DIM_POL, np.dtype("U1"), DIM_POL)
        # breakpoint()
        pol[:] = np.array(tuple(dic[phyvar][phyvar_keys[1]]), np.dtype("U1"))
        current_ncvar = handler.createVariable(phyvar, 'f4', (DIM_AZ, DIM_GRG, DIM_SAT, DIM_POL))
        current_ncvar.unit = unit
        current_ncvar.long_name = long_name
        # FIXME: this is a dirty way to store the real part of the macs also
        if phyvar == "imacs":
            phyvar2="rmacs"
            current_ncvar2 = handler.createVariable(phyvar2, 'f4', (DIM_AZ, DIM_GRG, DIM_SAT, DIM_POL))
            current_ncvar2.unit = unit
            current_ncvar2.long_name = long_name
        for (i_sat, sat) in enumerate(dic[phyvar].keys()):
            if sat == "incidence":
                continue
            for (i_pol, pol) in enumerate(dic[phyvar][sat].keys()):
                if phyvar == "imacs":
                    current_ncvar[..., i_sat, i_pol] = np.imag(dic[phyvar][sat][pol])
                    current_ncvar2[..., i_sat, i_pol] = np.real(dic[phyvar][sat][pol])
                else:
                    current_ncvar[..., i_sat, i_pol] = dic[phyvar][sat][pol]
        for key in secondary_variables:
            _tmp = handler.createVariable(key, dicattr[key]['type'],
                                          dicattr[key]['dimension'])
            _tmp.unit = dicattr[key]['unit']
            _tmp.long_name = dicattr[key]['long_name']
            if key in ('longitude', 'latitude'):
                _tmp[:] = dic['model'][key]
            else:
                _tmp[:] = dic[key]

        handler.created_time = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
        handler.description = "L1 for Harmony project build using stereoid tools"
        if global_attr is not None:
            set_global_attributes(handler, list_params_fwd, global_attr)
        logger.info(f"Saved {phyvar} in {_filename}\n")
        handler.close()

def save_L2(data_out: dict, par):
    
    # -- Set the output path
    main_out = getattr(par,'main_out')
    
    # Make folder for l1b products
    l2_dir = os.path.join(main_out,'L2')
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
                                'j1a': (('az','grg'),data_out['j1a']),
                                'j1b': (('az','grg'),data_out['j1b']),
                                'j1d0': (('az','grg'),data_out['j1d0']),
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
    description = "Simulated L1 Harmony residuals based on stereoid tools"
    res_out = xr.Dataset(   data_vars={
                                'u0_res': (('az','grg'), data_out['u0_res']),
                                'v0_res': (('az','grg'), data_out['v0_res']),
                                'nrcs_res': (('az','grg','sat','pol'), data_out['nrcs_res']),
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

def save_L2_old(filename: str, dic: dict, global_attr = None):
    try:
        os.remove(filename)
    except OSError:
        pass
    _path, _bn = os.path.split(filename)
    dicattr = set_attributes()
    handler = netCDF4.Dataset(filename, 'w')
    # Create the dimensions
    _shp = np.shape(dic['longitude'])
    handler.createDimension(DIM_AZ, _shp[0])
    handler.createDimension(DIM_GRG, _shp[1])
    for key in dic.keys():
        current_ncvar = handler.createVariable(key, 'f4', dicattr[key]['dimension'])
        current_ncvar[:] = dic[key][:]
        if key in dicattr.keys():
            current_ncvar.unit = dicattr[key]['unit']
            current_ncvar.long_name = dicattr[key]['long_name']
    handler.created_time = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
    handler.description = "L2 for Harmony mission build using stereoid tools"
    if global_attr is not None:
        set_global_attributes(handler, list_params_fwd, global_attr)
    handler.close()
