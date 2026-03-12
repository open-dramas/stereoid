# Harmony Ocean Scientific Workbench
# Main run script, alternative to command line

import stereoid.oceans.run_scenario as run_scenario

# Run the forward model
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_cali_tops_full.cfg'
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_uniform_wind.cfg'
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_noise_model.cfg'
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_cali_tops_small.cfg'
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_med.cfg'
cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_med_small.cfg'
# cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_barbados.cfg'
run_scenario.run_stereoid_fwd(cfg_file_fwd) 

# Run the inversion
# cfg_file_inv = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params.cfg'
# cfg_file_inv = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params_cali_small.cfg'
# cfg_file_inv = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params_cali_noprior.cfg'
# cfg_file_inv = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params_med.cfg'   
# cfg_file_inv = '/Users/pconroy/postdoc/projects/develop_swb/PAR/inv_params_barbados.cfg'
# run_scenario.run_inversion(cfg_file_inv)

# Run look-up table generation
# lut_cfg_path = '/Users/pconroy/postdoc/projects/develop_swb/PAR/lut_params.cfg'
# run_scenario.compute_lut(lut_cfg_path)    