import os
# -- Set this to the directory of your data and model results
import stereoid.utils.config as st_config
import pathlib
paths = st_config.parse(pathlib.Path('/Users/pconroy/postdoc/projects/test_swb/harmony/user_defaults.cfg'),
                        section="Paths")
# Path to PAR file
pardir = paths["par"]
path = paths["par"]
data = paths["data"]
results = paths["results"]

#lut_directory = os.path.join(data, 'lut')
lut_directory = '/Users/pconroy/postdoc/projects/test_swb/harmony/RESULTS/OceanE2E/LUTs/20220616'
lut_pattern = 'lut_20220616_companion400km_all.nc'
parfile = '/Users/pconroy/postdoc/code/stereoid/PAR/Hrmny_2021_1.cfg'
incident = 31
dau = 400E3

##### PC: added from fwd param file
model_run = 'California'
run='R13'
sc_run='S01'
noise = False
#####

#data_directory = os.path.join(data, 'SWAN')
data_directory = os.path.join(results, f'scenarios/{model_run}')

#_pattern = 'All_obs_California_T01_S01_add_doppler_SWAN_adjusted_RIM_10k_p_400_x_150_390_y_150_600_rot_-14_'

_pattern = f'All_obs_{model_run}_{run}_{sc_run}_{int(dau/1000):03d}_05'
_patternNonoise = f'All_obs_nonoise_{model_run}_{run}_{sc_run}_{int(dau/1000):03d}_05'

if noise == False:
    data_pattern = {'nrcs': f'nrcs_L1_{_patternNonoise}.nc', #f'nrcs_L1_{_pattern}_10.nc',
                    'dop': f'dop_L1_{_patternNonoise}.nc', #f'dop_L1_{_pattern}_10.nc',
                    'imacs': f'imacs_L1_{_pattern}.nc', #f'imacs_L1_{_pattern}_10.nc',
                    'cut_off': f'cut_off_L1_{_pattern}.nc', #f'cut_off_L1_{_pattern}_11.nc',
                    }
    model_file = os.path.join(data_directory, f'{_patternNonoise}.pyo')
else:
    data_pattern = {'nrcs': f'nrcs_L1_{_pattern}.nc', #f'nrcs_L1_{_pattern}_10.nc',
                    'dop': f'dop_L1_{_pattern}.nc', #f'dop_L1_{_pattern}_10.nc',
                    'imacs': f'imacs_L1_{_pattern}.nc', #f'imacs_L1_{_pattern}_10.nc',
                    'cut_off': f'cut_off_L1_{_pattern}.nc', #f'cut_off_L1_{_pattern}_11.nc',
                    }
    model_file = os.path.join(data_directory, f'{_pattern}.pyo')
dx = 1E3
subsample = [10, 10]
sigma_imacs = [8E-6, 8E-6] #PC: was 8E-6 #0.04E-3
#sigma_imacs = [1E-1, 1E-1] #PC: was 8E-6 #0.04E-3 for normalize=False
sigma_dir0 = [60, 30]
sigma_norm0 = [2.8, 0.8]
pyramid_factor = [10, 1]
threshold_cost = 40 #PC: was 40
threshold_nrcs = 1
half_filter_nrcs = 5
weight_imacs = [[0., 1., 0.], [1, 1, 1]]
# weight_imacs = [[0, 0., 0.], [0., 0., 0.]]
# weight_nrcs = [[1, 1., 1.], [1., 1., 1.]]
weight_nrcs = [[0., 1., 0.], [1., 1., 1.]]

fetch = 500e3



out_directory = paths["results"]
out_file = f'L2_{_pattern}'

## PC: added
normalise_imacs = False
filt_imacs = None
filt_cutoff = None
no_iwa = 0