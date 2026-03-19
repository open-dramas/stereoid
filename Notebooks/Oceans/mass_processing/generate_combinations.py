# generate_combinations.py
import itertools
import json
from datetime import datetime

PARAMS = {
    # "date": ["2022-01-20", "2022-01-21", "2022-01-22", "2022-01-23", "2022-01-24", "2022-01-25"],
    "date": ["2022-02-20", "2022-02-21", "2022-02-22", "2022-02-23", "2022-02-24", "2022-02-25"],
    # "date": ["2022-08-20", "2022-08-21", "2022-08-22", "2022-08-23", "2022-08-24", "2022-08-25"],
    "hour": list(range(24)),
    "orbit_num": [63, 92, 136, 41, 70, 143],
}

ASCENDING_ORBITS = {63, 92, 136}

keys = list(PARAMS.keys())
values = [PARAMS[k] for k in keys]

with open("/Users/pconroy/Desktop/combinations.jsonl", "w") as f:
    for date, hour, orbit_num in itertools.product(
        PARAMS["date"],
        PARAMS["hour"],
        PARAMS["orbit_num"],
    ):
        timestamp = datetime.strptime(
            f"{date} {hour:02d}", "%Y-%m-%d %H"
        ).strftime("%Y-%m-%dT%H:%M")
        
        timestamp_no_mins = datetime.strptime(
            f"{date} {hour:02d}", "%Y-%m-%d %H"
        ).strftime("%Y-%m-%dT%H")
        
        year = datetime.strptime(
            f"{date}", "%Y-%m-%d"
        ).strftime("%Y")
        
        month = datetime.strptime(
            f"{date}", "%Y-%m-%d"
        ).strftime("%m")

        combo = {
            "time": timestamp,
            "orbit_num": orbit_num,
            "ascending": orbit_num in ASCENDING_ORBITS,
            "scene_file": f'/project/harmony/Data/scenes/med/combined/scene_data_med_{year}{month}.nc',
            "spec_file": f'/project/harmony/Data/scenes/med/combined/ws_data_med_{year}{month}.nc',
            "run_name": f'med_orb{orbit_num}_{timestamp_no_mins}',
        }

        f.write(json.dumps(combo) + "\n")
