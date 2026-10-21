# Function Reference

This page maps the main workflows to their implementation modules. Argument, return-value, and behavior details live in the function docstrings; follow the source links to read them.

## Launch and orchestration

- Forward CLI: `run_harmony_fwd` in [`stereoid/cli.py`](../stereoid/cli.py).
- Inversion CLI: `run_harmony_inv` in [`stereoid/cli.py`](../stereoid/cli.py).
- Forward orchestration: `run_stereoid_fwd`, configuration loading via `read_fwd_config`, and inversion orchestration via `run_inversion` and `read_inv_config` in [`stereoid/oceans/run_scenario.py`](../stereoid/oceans/run_scenario.py).

## Forward-model stages

- Observation geometry and performance inputs: `build_geometry`, `build_performance_file` in [`observation_tools.py`](../stereoid/oceans/tools/observation_tools.py).
- Scene preparation and SWAN loading: `read_scene`, `cut_scene`, `project_deep_currents`, `read_swan_spectra` in [`scene_tools.py`](../stereoid/oceans/scene_preparation/scene_tools.py); California MAT reader in [`read_scenario_California.py`](../stereoid/oceans/scene_preparation/read_scenario_California.py).
- Wave spectra: `wave_number_grids_polar`, `spectrum_short_waves`, `compute_spec`, `make_SAR_spectra` in [`spectrum_tools.py`](../stereoid/oceans/forward_models/spectrum_tools.py); current modulation in [`high_resolution_var.py`](../stereoid/oceans/waves/high_resolution_var.py); wind-wave spectrum in [`wave_spectra.py`](../stereoid/oceans/waves/wave_spectra.py).
- Backscatter and Doppler: `backscatter_doppler`, `add_noise` in [`backscatter_doppler_tools.py`](../stereoid/oceans/forward_models/backscatter_doppler_tools.py); component wrappers in [`wrappers.py`](../stereoid/oceans/forward_models/wrappers.py); polar backscatter in [`backscatter.py`](../stereoid/oceans/forward_models/backscatter.py); Doppler model in [`Doppler.py`](../stereoid/oceans/forward_models/Doppler.py).
- Product writers and report: `save_l1b`, `save_l1c` in [`write_tools.py`](../stereoid/oceans/io/write_tools.py); `write_report_fwd` in [`postprocessing.py`](../stereoid/oceans/postprocessing.py).

## Inversion stages

- L1 and LUT readers: `read_L1_xr`, `read_lut` in [`read_tools.py`](../stereoid/oceans/io/read_tools.py).
- GMF transformation: `prepare_lut`, `lut_pol2cart`, `lut_xr2np` in [`lut_tools.py`](../stereoid/oceans/forward_models/lut_tools.py).
- Retrieval: `retrieve_wind`, `retrieval_3`, `filter_nrcs`, `mask_invalid_retrieval`, `retrieve_tsc` in [`retrieval_tools.py`](../stereoid/oceans/inversion/retrieval_tools.py).
- L2 output and report: `save_L2` in [`write_tools.py`](../stereoid/oceans/io/write_tools.py); `write_report_inv` in [`postprocessing.py`](../stereoid/oceans/postprocessing.py).

For an end-to-end narrative, see [Forward Model](forward-model.md) and [Inversion](inversion.md).
