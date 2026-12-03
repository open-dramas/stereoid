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
    """Run one wv_mode_ifremer batch (e.g. one slurm job).

    A batch is the imagettes of one UTC day, pass direction and polarization: the day
    of ``time``, ``ascending`` and ``txpol`` from the forward configuration, after
    applying ``overrides`` (e.g. ``{"time": "2014-05-02T00:00", "ascending": false,
    "txpol": "V"}``, one line of a JSONL file). The run is named
    ``<run_name>_<YYYYMMDD>_<asc|dsc>_tx_<v|h>``. Returns the overrides of the run.
    """
    overrides = dict(overrides or {})
    par = run_scenario.read_fwd_config(fwd_config_path)
    for key, value in overrides.items():
        setattr(par, key, value)
    day = read_scenarios_wvmode.wv_day(par)[0]
    ascending = str(getattr(par, 'ascending')).strip().lower() in ('true', '1')
    txpol = str(getattr(par, 'txpol')).strip().upper()
    batch = next((b for b in read_scenarios_wvmode.wv_mode_batches(par)
                  if np.datetime64(b['time']) == day and b['ascending'] == ascending and b['txpol'] == txpol), None)
    if batch is None:
        raise ValueError(f"No WV imagettes on {str(day)[:10]} "
                         f"({'ascending' if ascending else 'descending'}, txpol {txpol})")
    run_scenario.run_stereoid_fwd(fwd_config_path, overrides={**overrides, **batch})
    return batch


if __name__ == "__main__":
    run_mass_process()
