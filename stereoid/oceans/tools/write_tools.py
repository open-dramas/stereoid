import netCDF4
import numpy
import os
import re
import datetime


def save_lut(filename: str, dic: dict, fetch: float, incidence: numpy.array):
    _path, _bn = os.path.split(filename)
    for phyvar in ('nrcs', 'dop'):
        _filename = os.path.join(_path, f"{phyvar}_{_bn}")
        print(_filename)
        try:
            os.remove(_filename)
        except OSError:
            pass

        handler = netCDF4.Dataset(_filename, 'w')
        _shp = dic['nrcs']['HB']['M'].shape
        handler.createDimension('incidence', _shp[1])
        handler.createDimension('direction', _shp[0])
        handler.createDimension('nc', 1)
        if phyvar == 'nrcs':
            unit = 'dB'
            long_name = 'Backscatter for satellite '
        elif phyvar == 'dop':
            unit = 'Hz'
            long_name = 'Doppler for satellite '
        for sat in dic[phyvar].keys():
            if sat == "incidence":
                continue
            for pol in dic[phyvar][sat].keys():
                _name = f"{phyvar}_{sat}_{pol}"
                _tmp = handler.createVariable(_name, 'f4', ('direction', 'incidence'))
                _tmp.unit = unit
                _tmp.long_name = f"{long_name} {sat} with polarization {pol}"
                _tmp[:] = dic[phyvar][sat][pol]
        _tmp = handler.createVariable('incidence', 'f4', ('incidence',))
        _tmp.unit = 'degree'
        _tmp.long_name = 'Incidence'
        _tmp[:] = incidence
        _tmp = handler.createVariable('wind_direction', 'f4', ('direction',))
        _tmp.unit = 'degree'
        _tmp.long_name = 'Wind direction counter clockwise from the across track direction'
        _tmp[:] = dic['model']['wnd_dir'][:, 0]
        _tmp = handler.createVariable('wind_norm', 'f4', ('nc',))
        _tmp.unit = 'm/s'
        _tmp.long_name = 'Wind norm'
        _tmp[:] = dic['model']['wnd_norm'][0, 0]
        _tmp = handler.createVariable('fetch', 'f4', ('nc',))
        _tmp.unit = 'm'
        _tmp.long_name = 'Fetch distance'
        _tmp[:] = fetch

        handler.created_time = datetime.datetime.today().strftime('%Y-%m-%dT%H:%M:%SZ')
        handler.description = "Look up tables for Harmony project build using stereoid tools"

        handler.close()


def aggregate_luts(_pat: str, path: str):

    pattern = _pat + "_wind_(?P<wind>\d{2})_fetch_(?P<fetch>\d{6}).nc"
    ofile = os.path.join(path, f'{_pat}.nc')
    try:
        os.remove(ofile)
    except OSError:
        pass

    regex = re.compile(pattern).search
    listfile = []
    listwind = []
    listfetch = []

    for dir_path, _, filenames in os.walk(path):
        for filename in filenames:
            match = regex(filename)
            if match:
                listfile.append(filename)
                listwind.append(int(match.group("wind")))
                listfetch.append(int(match.group("fetch")))

    _ind = numpy.argsort(listfile)
    listfile = numpy.array(listfile)[_ind]
    listwind = numpy.array(listwind)[_ind]
    listfetch = numpy.array(listfetch)[_ind]

    _tmpdic = {}
    fill_value = 1.0e+36
    first = True
    for filename in listfile:
        handler = netCDF4.Dataset(os.path.join(path, filename), 'r')
        for key in handler.variables.keys():
            if first:
                _tmpdic[key] = {}
                _tmpdic[key]['array'] = []
                _tmpdic[key]['mask'] = []
            _var = numpy.ma.array(handler[key][:])
            if "dop" in key or "nrcs" in key:
                _shape = numpy.shape(_var)
            _mask = numpy.ma.getmaskarray(_var)
            _var = numpy.ma.masked_where((_mask | numpy.isnan(_var)), _var)
            _tmpdic[key]['array'].append(_var)
            _tmpdic[key]['mask'].append(_mask)
        if first:
            for attrname in handler[key].ncattrs():
                _tmpdic[key][attrname] = getattr(handler[key], attrname)
            metadata = {}
            for attrname in handler.ncattrs():
                metadata[attrname] = getattr(handler, attrname)
        handler.close()
        first = False
    ddict = {}
    for key in handler.variables.keys():
        ddict[key] = {}
        ddict[key]['_FillValue'] = fill_value
        ddict[key]['array'] = numpy.stack(_tmpdic[key]["array"])
        ddict[key]['array'][numpy.isnan(ddict[key]['array'])] = fill_value
        for attrname in _tmpdic[key].keys():
            if attrname == 'array' or attrname == 'mask':
                continue
            ddict[key][attrname] = _tmpdic[key][attrname]
    for key in ("incidence", "wind_direction"):
        ddict[key]["array"] = _tmpdic[key]["array"][0]
    ofid = netCDF4.Dataset(ofile, 'w')
    inc = ofid.createDimension('incidence', _shape[1])    # latitude axis\n",
    wdir = ofid.createDimension('direction', _shape[0])   # longitude axis\n",
    wf = ofid.createDimension('wind_fetch', len(listfile))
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
        for k, v in  ddict[key].items():
            if k != 'array' and k!= '_FillValue':
                setattr(_tmp, k, v)
        if _shape[1] == 1:
            _tmp[:] = _var[:, 0]
        else:
            _tmp[:] = _var
    ofid.close()
