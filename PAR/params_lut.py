import os

# Set this to the directory of your data and model results
path = '/mnt/data/Harmony'
progress_bar = True
noise = False
nprocessor = 18

# -- Satellite parameters
# distance between satellites
dau = 350E3 # should be consistent with the PAR file
incident_angle = 31
# Mode for SAR: either WM or IWS
mode = "IWS"
run_id = f'ocean_{mode}'
pardir = os.path.join(path, 'PAR')
pardir = '/home/lgaultier/src/stereoid/PAR/'
parfile = os.path.join(pardir, f'Harmony_{run_id}.cfg')
# some additional information
rx_ipc_name = "tud_2020_tripple_ati"
rx_cpc_name = "tud_2020_tripple_ati"
az_res_dct = {"WM": 5, "IWS": 20}
az_res = az_res_dct[mode]
b_ati = 9

# polarizations
txpol = 'V'
rxpolbase = 'mM'

# -- LUT Parameters
# Wind Range for LUT computation: [min, max, step] in m/s
# Default [5, 22, 2]
lut_wind_range = [4, 22, 1]
# Wave age range: [min max step] , default [0.5, 2, 0.05]
lut_iwa_range = [0.5, 2, 0.05]
# Incidence range (size of the observed scene): [range_max, nb of points] in k
# Default [250e3, 10], range should not inceed 250 km
lut_incidence_range = [250e3, 20]

# -- Dynamical model parameters
# paths for ocean model
model_run = 'California'
scn_dir =  os.path.join(path, model_run)
scn_file = os.path.join(scn_dir, 'ocean_lionel.mat')
sizeaz = [200E3, 210E3]
sizer = [300E3, 310E3]

# -- Wave model parameters
# paths to SWAN wave spectra
run='R13'
#swan_dir = os.path.join(path, 'RESULTS', 'SWAN')
swan_dir = '/home/lgaultier/src/stereoid/assets/test'
swan_file = os.path.join(swan_dir, f'specCal_{run}.xarray')
read_from_netcdf = True
# Spatial sampling of spectra
spec_samp=10 # in case of 1000 m resolution, 10 = each 10 km one spectrum
# Minimum Wave length
lambda_min = 0.01
# Maximum Wave length
lambda_max = 1000
# Number of frequencies single side (total 2*n_k -1)
n_k = 200
# Fetch for short waves
fetch = 100E3

# -- Output parameters
# output paths
sc_run='lut_20220409'
main_out = os.path.join(path, 'RESULTS', 'Scenarios', model_run)
os.makedirs(main_out, exist_ok=True)
pattern =  sc_run #f'{model_run}_{run}_{sc_run}_{int(dau/1000):03d}'
sigma_file = os.path.join(main_out, f'Backscatter_{pattern}.nc')
Doppler_file = os.path.join(main_out, f'Doppler_{pattern}.nc')
spectra_file = os.path.join(main_out, f'Spectra_{pattern}_{spec_samp:02d}.nc')
obs_file = os.path.join(main_out, f'{pattern}_')
obs_nonoise_file = os.path.join(main_out, f'{pattern}_')
