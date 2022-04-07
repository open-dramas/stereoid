import netCDF4
import numpy
import os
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
            for pol in dic[phyvar][sat].keys():
                if pol == "incidence":
                    continue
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
