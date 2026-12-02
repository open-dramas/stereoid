import sys
import json
import stereoid.oceans.run_scenario as run_scenario
import stereoid.oceans.scene_preparation.read_scenarios_wvmode as read_scenarios_wvmode

# This exists as an access point for slurm job arrays to run many instances of the SWB while overriding certain
# specified parameters

def run_mass_process():
    options = json.loads(sys.argv[1])
    fwd_config_path = '/project/harmony/Share/med/PAR/fwd_params_med.cfg'

    run_scenario.run_stereoid_fwd(fwd_config_path, overrides=options)


def run_wv_mode_batch(fwd_config_path, batch_index=None):
    """Run one batch of a wv_mode_ifremer forward run (e.g. one slurm array task).

    One batch per day, pass direction and polarization (run name
    ``<run_name>_<YYYYMMDD>_<asc|dsc>_tx_<v|h>``); together they cover every station of
    the WV station file. Each batch sets ``time``, ``ascending`` and ``txpol``. With
    ``batch_index=None`` only the number of batches is printed and returned, to size
    the job array.
    """
    batches = read_scenarios_wvmode.wv_mode_batches(run_scenario.read_fwd_config(fwd_config_path))
    if batch_index is None:
        print(f"{len(batches)} batches")
        return len(batches)
    run_scenario.run_stereoid_fwd(fwd_config_path, overrides=batches[int(batch_index)])


if __name__ == "__main__":
    run_mass_process()
