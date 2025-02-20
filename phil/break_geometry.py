import stereoid.utils.tools as tools
import stereoid.oceans.tools.observation_tools as obs_tools

param_file = '/Users/pconroy/postdoc/projects/test_swb/harmony/PAR/params_lut_testlocal.py'
par = tools.load_python_file(param_file)

par.lut_incidence_range = [350E3,1]

obs_geo = obs_tools.build_geometry(par.parfile, incident=30, dau=350)