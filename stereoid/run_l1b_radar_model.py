# Run this script to generate L1b files that may be missing/ change the applied noise model
# Noise-free intermediate file needed

import stereoid.oceans.run_scenario as run_scenario

cfg_file_fwd = '/Users/pconroy/postdoc/projects/develop_swb/PAR/fwd_params_med_mass.cfg'
run_scenario.generate_l1b_from_intermediate(cfg_file_fwd) 