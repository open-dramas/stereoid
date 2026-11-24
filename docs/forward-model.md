# Forward Model

The forward model simulates Harmony/Sentinel-1 observations from an ocean scene and directional wave spectrum. It writes requested Level-1b (L1b) and Level-1c (L1c) products in NetCDF format.

## Launch

Use either the CLI or the forward-model call in [`RUN_SWB_MAIN.py`](../stereoid/RUN_SWB_MAIN.py):

```sh
harmulator_fwd /path/to/fwd_params.cfg
```

Both routes call `stereoid.oceans.run_scenario.run_stereoid_fwd(config_path)`. See [Running Stereoid](running.md) for using a project-local copy of the launcher.

## Inputs

The forward configuration needs, at minimum:

- `main_path` and a unique `run_name` for output placement.
- `mission_config_file` for mission and formation parameters.
- `scene_file` and a `model_reader` compatible with that scene.
- `spec_file` and `spec_model` (`SWAN` or `WW3`) for the long-wave spectrum.
- Scene crop/resolution and spectral settings appropriate to the input data.

The checked-in [`forward template`](../PAR/fwd_params_template.cfg) uses placeholder paths. Copy it to a project-specific location and review [Configuration](configuration.md) before running.

## Processing sequence

![Forward model processing chain](images/L1_flowchart.jpg)

1. `read_fwd_config` loads the forward and mission configurations and derives mission-dependent values and the run directory.
2. `build_geometry` creates Sentinel-1 and the two companion geometries for the orbit direction given by `ascending`. `build_performance_file` resolves radar-performance inputs for the noise model.
3. `read_scene` selects the configured scene reader, crops and resamples scene fields, derives wind/current quantities and gradients, and optionally saves `input_scene/input_scene.nc`.
4. The selected wave-spectrum branch reads SWAN or WW3 data. The observation geometries are set to the scene swath. `spectrum_short_waves` prepares a short-wave spectrum and current-modulation transfer functions.
5. When `l1_variables` requests `COV`, `NRCS`, or `GDC`, `backscatter_doppler` computes the noise-free L1b dataset. `save_l1b` writes the requested products. If `noise=True`, `add_noise` simulates instrument/acquisition errors (TOPS bursts in IWS mode, per-pixel noise in WM mode) and `save_l1b` writes the noisy products.
6. When `l1_variables` requests `ICSM`, `MACS`, or `cutoff`, `make_SAR_spectra` computes L1c products and `save_l1c` writes them. This step is skipped when all requested L1c files already exist in the run directory.
7. If `save_report=True`, `write_report_fwd` creates a PDF processing report.
8. The effective forward configuration and a copy of its mission configuration are saved in the run directory's `cfg/` folder.

The orchestration and numerical stages are described in more detail by their docstrings; see the [Function Reference](function-reference.md).

## Scattering components

The co-pol NRCS and Doppler are the sum of Bragg, specular and wave-breaking scattering. The cross-pol part contains wave breaking and Bragg scattering (Kudryavtsev et al., 2019), each with its own Doppler, for Sentinel-1 and for the companions. The SAR spectra (L1c) use only the wave-breaking cross-pol term, so the `m`-pol spectra are not fully consistent with the `m`-pol NRCS.

## Noise model

- **NRCS and Doppler:** in IWS the TOPS bursts are simulated at 200 m posting and filtered back to the L1b grid with a Gaussian of one L1b pixel full width at half maximum. The companion Doppler error uses the NESZ of a single ATI phase centre. The ATI lag and ambiguity performance are evaluated at the Sentinel-1 incidence.
- **Covariance:** the noise follows from the channel powers (NRCS + NESZ), the number of looks and the `m`-`M` correlation, and the NRCS gain error is applied.
- **Cross-pol Doppler:** the standard deviation is the geometric mean of the `m` and `M` values, which is an approximation.

## Products and output layout

The run directory is created under `main_path/RESULTS/run_name`. Depending on selected products and options, it contains:

- `input_scene/input_scene.nc`: saved input wind/current scene when `save_input_scene=True`.
- `intermediate/`: noise-free products and, when `save_intermediate_vars=True`, an intermediate dataset that may be reused by a later run.
- `L1b/`: requested noisy Level-1b products when noise is enabled.
- `L1c/`: requested SAR co-/cross-spectra, MACS, and cutoff products.
- `swb_report_fwd_*.pdf`: report when `save_report=True`.
- `cfg/fwd_params.cfg`: the forward configuration used for the run.
- `cfg/mission_config.cfg`: a copy of the mission configuration used for the run.

An existing noise-free intermediate dataset is reused rather than recomputed, and so are existing L1c products. Remove them, or use a new `run_name`, after changing settings that affect them. The report reads the noisy `L1b` products, so `save_report=True` needs `noise=True`. With `save_intermediate_vars=False`, the full intermediate dataset is not newly saved.

## Template defaults

The current forward template selects the California scene reader, SWAN spectra, IWS mode, noise, input-scene saving, and report generation. It requests all listed L1b and L1c products. These are template choices, not universal defaults: edit them for the scene, performance needs, and outputs required by a run.
