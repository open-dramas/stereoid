import stereoid.oceans.run_scenario as run_scenario
import stereoid.utils.tools as tools

# Test run the forward model
cfg_file_fwd = '/Users/pconroy/postdoc/code/stereoid/PAR/fwd_model_params.cfg'
run_scenario.run_stereoid_fwd(cfg_file_fwd) 

# Test the inverse model
# param_file_inv = '/Users/pconroy/postdoc/code/stereoid/PAR/params_inversion_phil.py'
# p = tools.load_python_file(param_file_inv)
# run_scenario.run_inversion(p)

# cfg_file_inv = '/Users/pconroy/postdoc/code/stereoid/PAR/inv_params.cfg'
# run_scenario.run_inversion(cfg_file_inv)

# param_file_lut = '/Users/pconroy/postdoc/projects/test_swb/harmony/PAR/params_lut_testlocal.py'
# p = tools.load_python_file(param_file_lut)
# run_scenario.compute_lut(p)

# lut_cfg_path = '/Users/pconroy/postdoc/code/stereoid/PAR/lut_params.cfg'
# run_scenario.compute_lut(lut_cfg_path)