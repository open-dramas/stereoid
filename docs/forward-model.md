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
4. `prepare_wave_spectrum` reads the SWAN or WW3 spectra, converts them to m² Hz⁻¹ deg⁻¹ in the nautical convention and rotates them to the scene grid. The observation geometries are set to the scene swath. `spectrum_short_waves` prepares a short-wave spectrum and current-modulation transfer functions.
5. When `l1_variables` requests `COV` or `GDC`, `backscatter_doppler` computes the noise-free L1b dataset. `save_l1b` writes the requested products. If `noise=True`, `add_noise` simulates instrument/acquisition errors (TOPS bursts in IWS mode, per-pixel noise in WM mode) and `save_l1b` writes the noisy products.
6. When `l1_variables` requests `ICSM`, `MACS`, or `cutoff`, `make_SAR_spectra` computes L1c products and `save_l1c` writes them. This step is skipped when all requested L1c files already exist in the run directory.
7. If `save_report=True`, `write_report_fwd` creates a PDF processing report. In wave mode (`mode = WM`) it holds only the SAR spectra and the configuration tables, with no scene, intermediate or L1b fields.
8. The effective forward configuration and a copy of its mission configuration are saved in the run directory's `cfg/` folder.

The orchestration and numerical stages are described in more detail by their docstrings; see the [Function Reference](function-reference.md).

## Sentinel-1 wave mode imagettes

The `wv_mode_ifremer` scene reader runs the forward model on Sentinel-1 wave mode (WV) imagettes, using the WAVEWATCH III spectra and winds that Ifremer colocated with them. Start from [`fwd_params_wv_mode_batch_template.cfg`](../PAR/fwd_params_wv_mode_batch_template.cfg).

- **Input:** a WW3 station file with one station per imagette, given as both `scene_file` and `spec_file` (see [Forward model interfaces](interfaces-forward-model.md#scene-file)). The WW3 run has no currents.
- **Sparse scene:** the imagettes are not on a common grid. The scene is an `(n, 2)` grid with one imagette per cell: wv1 imagettes in the first `grg` column, wv2 imagettes in the second, each column in time order. The column spacing is set so that the geometry gives the wv1 incidence (`inc_near = 23`) in the first column and the wv2 incidence (36.5°) in the second. Empty cells are NaN.
- **Radar frame:** the wind and spectrum of each imagette are rotated into its own radar frame using its along-track heading. Each cell takes its spectrum from its own station, and `spec_samp` is forced to `[1, 1]`.
- **Selection:** a run takes the imagettes of one UTC day, the day of `time` (format `%Y-%m-%dT%H:%M`). `ascending` selects ascending or descending passes and `txpol` the polarization (`V` for VV imagettes, `H` for HH imagettes).
- **Products:** the template requests L1c only (`ICSM`, `MACS`, `cutoff`), so the L1b step is skipped. With `save_report = True` (and `ICSM` requested), the report starts with a map of the simulated imagettes and shows up to 4 imagettes per WV swath, one page per swath (highlighted on the map): each imagette's WW3 `efth` as a polar plot in its radar frame, with the wind direction, next to the HA, S1 and HB image cross-spectra on one colour scale (HA and HB receive `M` for transmit V and `m` for transmit H; S1 receives V or H). The L1c files have a `station` coordinate that links each cell to its imagette.
- **Batch runs:** `stereoid.oceans.mass_processing.run_wv_mode_batch(config_path, overrides)` runs one batch: the imagettes on the day of `time` with the pass direction `ascending` and polarization `txpol`, taken from the configuration after the optional `overrides` (for example `{"time": "2014-05-02T00:00", "ascending": false, "txpol": "V"}`, one line of a JSONL file per job). The runs are named `<run_name>_<YYYYMMDD>_<asc|dsc>_tx_<v|h>`. Each run holds all of its imagettes in memory: with `SAR_spectra_lambda_max = 2000` and noise on, about 46 MB per grid row, or 4 to 11 GB for one day of imagettes.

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

An existing noise-free intermediate dataset is reused rather than recomputed, and so are existing L1c products. Remove them, or use a new `run_name`, after changing settings that affect them. Outside wave mode the report reads the noisy `L1b` products, so `save_report=True` needs `noise=True`. With `save_intermediate_vars=False`, the full intermediate dataset is not newly saved.

## Template defaults

The current forward template selects the California scene reader, SWAN spectra, IWS mode, noise, input-scene saving, and report generation. It requests all listed L1b and L1c products. These are template choices, not universal defaults: edit them for the scene, performance needs, and outputs required by a run.
