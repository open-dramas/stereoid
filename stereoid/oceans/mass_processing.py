import sys
import json
import stereoid.oceans.run_scenario as run_scenario

# This exists as an access point for slurm job arrays to run many instances of the SWB while overriding certain 
# specified parameters

def run_mass_process():
    options = json.loads(sys.argv[1])
    fwd_config_path = '/project/harmony/Share/med/PAR/fwd_params_med.cfg'
    
    run_scenario.run_stereoid_fwd(fwd_config_path, overrides=options)
    
if __name__ == "__main__":
    run_mass_process()
