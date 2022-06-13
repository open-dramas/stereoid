import netCDF4
import pickle
from typing import Optional


def read_pickle(ifile: str) -> dict:
    with open(ifile, 'rb') as f:
        dic = pickle.load(f)
    return dic


def read_netcdf(ifile: str, var: str) -> dict:
    dic = {}
    handler = netCDF4.Dataset(ifile, 'r')
    for key in handler.variables.keys():
        dic[key] = handler[key][:]
    handler.close()
    return dic


def read_netcdf_old(ifile: str, var: str) -> dict:
    dic = {}
    handler = netCDF4.Dataset(ifile, 'r')
    for key in handler.variables.keys():
        if var in key:
            _key = key.split('_')
            pol = _key[-1]
            sat = _key[-2]
            if var not in dic.keys():
                dic[var] = {}
            if sat not in dic[var].keys():
                dic[var][sat] = {}
            dic[var][sat][pol] = handler[key][:]
        else:
            dic[key] = handler[key][:]
    handler.close()
    return dic
