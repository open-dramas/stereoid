import numpy as np
import matplotlib.pyplot as plt
import stereoid.utils.tools as tools
import stereoid.oceans.run_scenario as run_scenario


# Test run the forward model
# param_file_fwd = '/Users/pconroy/postdoc/code/stereoid/PAR/params_scientific_workbench_phil_test.py'
# p = tools.load_python_file(param_file_fwd)
# run_scenario.run_stereoid_fwd(p) 

# Test the inverse model
param_file_inv = '/Users/pconroy/postdoc/code/stereoid/PAR/params_inversion_phil.py'
p = tools.load_python_file(param_file_inv)
run_scenario.run_inversion(p)

# param_file_lut = '/Users/pconroy/postdoc/projects/test_swb/harmony/PAR/params_lut_testlocal.py'
# p = tools.load_python_file(param_file_lut)
# run_scenario.compute_lut(p)