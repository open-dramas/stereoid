import os
from pathlib import Path

import stereoid.utils.config as st_config
# Set this to the directory of your data and model results
user_cfg_path = Path("/Users/plopezdekker/Documents/CODE/STEREOID/PAR/").expanduser() / "user.cfg"
#user_cfg_path = "/Users/plopezdekker/Documents/CODE/STEREOID/PAR/user.cfg"
paths = st_config.parse(user_cfg_path, section="Paths")
# Path to PAR file
pardir = paths["par"]
path = paths["par"]
results_dir = paths["results"]

lut_directory = results_dir / "OceanE2E" / "LUTs" / "20220616"
lut_pattern = 'lut_20220616_companion400km_all.nc'
run_id = f'2021_1'
parfile = pardir / f'Hrmny_{run_id}.cfg'
incident = 31
dau = 400E3

data_directory = results_dir / "OceanE2E/EUREC4A/SWB/SWAN/"
#imacs_L1_All_obs_DALES_EUREC4A_R02_DALES_SWAN_10k_p_400_x_025_144_y_025_144_rot_11_11.nc
_pattern = "All_obs_DALES_EUREC4A_R02_DALES_SWAN_10k_p_400_x_025_144_y_025_144_rot_11_11"
data_pattern = {'nrcs': f'nrcs_L1_{_pattern}.nc',
                'dop': f'dop_L1_{_pattern}.nc',
                'imacs': f'imacs_L1_{_pattern}.nc',
                'cut_off': f'cut_off_L1_{_pattern}.nc',
                }
dx = 400
subsample = [11, 11, 11]
sigma_imacs = [1E-6, 1E-6, 1E-6]
sigma_dir0 = [10, 10, 10]
sigma_norm0 = [7, 5, 2.5]
pyramid_factor = [27, 11, 1]
threshold_cost = 40
threshold_nrcs = 1
half_filter_nrcs = 5
weight_imacs = [[0.5, 1.0, 1.], [0.5, 1.0, 1.], [0.5, 1.0, 1.]]
weight_nrcs = [[0.5, 1.0, 1.], [0.5, 1.0, 1.], [0.5, 1.0, 1.]]
fetch = 400e3

model_file = os.path.join(data_directory, f'{_pattern}.pyo')
out_directory = paths["results"] / "OceanE2E/EUREC4A/SWB/SWAN/pyramidal"
out_file = f'L2_pyramidal_{_pattern}'

