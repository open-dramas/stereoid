import os
# -- Set this to the directory of your data and model results
import stereoid.utils.config as st_config
import pathlib
paths = st_config.parse(pathlib.Path('/home/lgaultier/src/stereoid/PAR/user_defaults.cfg'),
                        section="Paths")
# Path to PAR file
pardir = paths["par"]
path = paths["par"]
data = paths["Data"]

lut_directory = os.path.join(data, 'lut')
lut_pattern = 'lut_20220531_companion400km.nc'
parfile = '/home/lgaultier/src/stereoid/PAR/Hrmny_2021_1.cfg'
incident = 31
dau = 450E3

data_directory = os.path.join(data, 'l1')
_pattern = 'All_obs_California_R13_S01_400_05.nc'
data_pattern = f'L1_{_pattern}'
dx = 1E3
subsample = [5, 5]
sigma_imacs = 2E-6 #0.04E-3
sigma_dir0 = 20
sigma_norm0 = 0.7
fetch = 500e3

model_file = os.path.join(data_directory, f'_pattern[:-3].pyo')

out_directory = paths["results"]
out_file = f'L2_{_pattern}'
