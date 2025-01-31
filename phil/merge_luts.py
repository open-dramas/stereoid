import xarray as xr
import os
import re
import numpy as np

lut_dir = '/Users/pconroy/postdoc/projects/gen_lut/20250117'
files=os.listdir(lut_dir)
dau=350
date='20250117'

iwa  = []
wind = []

for file in files:
    
    # Find range of winds present in dataset
    windIdx = re.search('wind',file).span()[1]+1 # type: ignore
    _wind = file[windIdx:windIdx+2]
    
    if _wind not in wind:
        wind.append(_wind)
    
    # Find range of iwas present in dataset
    iwaIdx = re.search('iwa',file).span()[1]+1 # type: ignore
    _iwa = file[iwaIdx:iwaIdx+3]
    
    if _iwa not in iwa:
        iwa.append(_iwa)
        
# Aggregate all the iwas
dopLut      = xr.Dataset()
nrcsLut     = xr.Dataset()
imacsLut    = xr.Dataset()
cutoffLut   = xr.Dataset()

for _wind in wind:
    for _iwa in iwa:
        
        # Check if this combo exists
        dopFilename = 'dop_lut_' + date + '_companion' + str(dau) + 'km_wind_' + str(_wind) + '_iwa_' + str(_iwa) + '.nc'
        dopFilepath = os.path.join(lut_dir,dopFilename)
        
        if os.path.isfile(dopFilepath):
            
            windVal = float(_wind)
            iwaVal  = float(_iwa) / 100
            
            dopFile = xr.open_dataset(dopFilepath)
            
            dopLut = xr.merge([dopLut,dopFile])
            