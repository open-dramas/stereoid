import os

# Set this to the directory of your data and model results
import stereoid.utils.config as st_config
import pathlib
paths = st_config.parse(pathlib.Path('/Users/pconroy/postdoc/projects/test_swb/harmony/user_defaults.cfg'),
                        section="Paths")
#path to PAR file
# Set this to the directory of your data and model results
pardir = paths["par"]
path = paths["main"]
datadir = paths["data"]
progress_bar = True
noise = True

# -- Satellite parameters
# distance between satellites
dau = 400E3 # should be consistent with the PAR file
incident_angle = 31
# Mode for SAR: either WM or IWS
mode = "IWS"
run_id = f'ocean_{mode}'
parfile = os.path.join(pardir, f'Hrmny_2021_1.cfg')
# some additional information
# rx_ipc_name = "tud_2020_tripple_ati"
# rx_cpc_name = "tud_2020_tripple"
rx_ipc_name = "hrmny_2021_tripple_ati"
rx_cpc_name = "hrmny_2021_tripple"
az_res_dct = {"WM": 5, "IWS": 20}
az_res = az_res_dct[mode]
b_ati = 10

# polarizations
txpol = 'V'
rxpolbase = 'mM'

# Add or not the current Doppler_
add_current_Doppler = True

# -- Dynamical model parameters
# paths for ocean model
model_run = 'California'
model_reader = "California"
rot_angle = -14
scn_dir =  os.path.join(datadir, 'OceanModels/' + model_run)
# scn_dir =  os.path.join(path, model_run)
scn_file = os.path.join(scn_dir, 'ocean_lionel.mat')
sizeaz = [150E3, 600E3]
sizer = [150E3, 390E3]
l1_resolution = 1E3

# -- Wave model parameters
# paths to SWAN wave spectra
run='T01'
#swan_dir = os.path.join(path, 'RESULTS', 'SWAN')
swan_dir = '/Users/pconroy/postdoc/projects/test_swb/harmony/DATA/OceanModels/California/SWAN/'
swan_file = os.path.join(swan_dir, f'specCal_{run}.nc')
read_from_netcdf = False # False for full extent owen
swan_as_nc = True # True for full extent owen
# Minimum Wave length
lambda_min = 0.005
# Maximum Wave length
lambda_max = 500
# Number of frequencies/wavenumbers single side (total 2*n_k -1)
n_k = 128
# Fetch for short waves
fetch = 100E3

# -- SAR spectrum parameters
# Maximum wavelength in SAR spectra (inherent scene size)
SAR_spectra_lambda_max = 2000 #m
# Spatial sampling of spectra
spec_samp=[10, 10] # (km) in case of 1000 m resolution, 10 = each 10 km one spectrum
# Number of looks (should be coupled to SAR_spectra_lambda_max and spec_samp)
SAR_spectra_looks = 25
spec_type_doppler_backscatter = "SWAN_noneq"
spec_type_imacs_cutoff = "SWAN_noneq"
# Separating wave number for merging the long and short wave spectra.
k_l = None

# -- Output parameters
# output paths
sc_run='S03'
main_out = os.path.join(paths['results'], 'Scenarios', model_run)
os.makedirs(main_out, exist_ok=True)
pattern = f'{model_run}_{run}_{sc_run}_{int(dau/1000):03d}'
sigma_file = os.path.join(main_out, f'Backscatter_{pattern}.nc')
Doppler_file = os.path.join(main_out, f'Doppler_{pattern}.nc')
spectra_file = os.path.join(main_out, f'Spectra_{pattern}_{spec_samp[0]:02d}.nc')
obs_file = os.path.join(main_out, f'All_obs_{pattern}_{spec_samp[0]:02d}')
obs_nonoise_file = os.path.join(main_out, f'All_obs_nonoise_{pattern}_{spec_samp[0]:02d}')
