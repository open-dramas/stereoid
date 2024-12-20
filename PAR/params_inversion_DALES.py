import os
from pathlib import Path

import stereoid.utils.config as st_config
# Set this to the directory of your data and model results
user_cfg_path = Path("/data1/atheodosiou/PAR/").expanduser() / "user.cfg"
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

data_directory = results_dir / "OceanE2E/Scenarios/DALES_EUREC4A/"
_pattern = "All_obs_DALES_EUREC4A_R02_DALES_SWAN_10k_p_400_x_025_144_y_025_144_rot_11_11"
data_pattern = f'L1_{_pattern}.nc'
dx = 400
subsample = [11, 11]
sigma_imacs = 2E-7
sigma_dir0 = 20
sigma_norm0 = 0.7
fetch = 500e3

model_file = os.path.join(data_directory, f'{_pattern}.pyo')
out_directory = paths["results"] / "OceanE2E/Scenarios/DALES_EUREC4A/L2/SWAN"
out_file = f'L2_varying_iwa_{_pattern}'
