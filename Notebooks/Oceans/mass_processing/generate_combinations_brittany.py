# generate_combinations_brittany.py
import itertools
import json

import numpy as np
import pandas as pd
import xarray as xr

# Local copy of the combined scene, used only to read the scene times (written by view_brittany_data.ipynb)
LOCAL_SCENE_FILE = '/Users/pconroy/postdoc/projects/Brittany/combined_scenes/scene_data_brittany_2026-03.nc'

# Paths as seen by the cluster jobs
SCENE_DIR = '/project/harmony/Data/scenes/brittany/combined'

ORBIT_NUMS = [34,107,85,159]
ASCENDING_ORBITS = {34,107}

with xr.open_dataset(LOCAL_SCENE_FILE) as scene:
    times = pd.to_datetime(np.unique(scene.time.values))

with open("/Users/pconroy/postdoc/projects/brittany/combinations_mar.jsonl", "w") as f:
    for t, orbit_num in itertools.product(times, ORBIT_NUMS):
        timestamp = t.strftime("%Y-%m-%dT%H:%M")
        timestamp_no_mins = t.strftime("%Y-%m-%dT%H")
        year = t.strftime("%Y")
        month = t.strftime("%m")

        combo = {
            "time": timestamp,
            "orbit_num": orbit_num,
            "ascending": orbit_num in ASCENDING_ORBITS,
            "scene_file": f'{SCENE_DIR}/scene_data_brittany_{year}-{month}.nc',
            "spec_file": f'{SCENE_DIR}/ws_data_brittany_{year}-{month}.nc',
            "run_name": f'brittany_orb{orbit_num}_{timestamp_no_mins}',
        }

        f.write(json.dumps(combo) + "\n")
