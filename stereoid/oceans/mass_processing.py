import sys
import json
import numpy as np
import stereoid.oceans.run_scenario as run_scenario
import stereoid.oceans.scene_preparation.read_scenarios_wvmode as read_scenarios_wvmode

# This exists as an access point for slurm job arrays to run many instances of the SWB while overriding certain
# specified parameters

def run_mass_process():
    options = json.loads(sys.argv[1])
    fwd_config_path = '/project/harmony/Share/med/PAR/fwd_params_med.cfg'

    run_scenario.run_stereoid_fwd(fwd_config_path, overrides=options)


def run_wv_mode_batch(fwd_config_path, overrides=None):
    """Run the wv_mode_ifremer batches of one day (e.g. one slurm array task).

    The day is the UTC day of ``time`` in the forward configuration, after applying
    ``overrides`` (e.g. one line of a JSONL file such as ``{"time": "2014-05-02T00:00"}``).
    One run is made for each pass direction and polarization with imagettes on that
    day, named ``<run_name>_<YYYYMMDD>_<asc|dsc>_tx_<v|h>``; each sets ``time``,
    ``ascending`` and ``txpol``. Returns the overrides of the runs.
    """
    overrides = dict(overrides or {})
    par = run_scenario.read_fwd_config(fwd_config_path)
    for key, value in overrides.items():
        setattr(par, key, value)
    day = read_scenarios_wvmode.wv_day(par)[0]
    batches = [b for b in read_scenarios_wvmode.wv_mode_batches(par) if np.datetime64(b['time']) == day]
    if not batches:
        raise ValueError(f"No WV imagettes on {str(day)[:10]}")
    for batch in batches:
        run_scenario.run_stereoid_fwd(fwd_config_path, overrides={**overrides, **batch})
    return batches


if __name__ == "__main__":
    run_mass_process()
