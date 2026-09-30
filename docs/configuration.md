# Configuration

Stereoid uses `.cfg` files parsed by `drama.io.cfg.ConfigFile`. Begin with a template under [`PAR/`](../PAR/) and keep run-specific copies, paths, and outputs outside the Git checkout.

## Forward configuration

The main forward settings are grouped here by purpose:

| Purpose | Common settings | Notes |
| --- | --- | --- |
| Paths | `main_path`, `mission_config_file`, `scene_file`, `spec_file` | Replace every placeholder with a path available to the run environment. |
| Run/output | `run_name`, `l1_variables`, `noise`, `save_input_scene`, `save_intermediate_vars`, `save_report` | `l1_variables` controls which L1b/L1c products are generated. |
| Mission | `mode`, `inc_near`, `txpol`, `rxpolbase`, `rx_cpc_name`, `rx_ipc_name` | Must match the mission configuration and performance data. |
| Scene | `model_reader`, `scenario`, `sizeaz`, `sizer`, `rot_angle`, `l1_resolution` | Reader-specific options determine crop and track handling. |
| Spectrum | `spec_model`, `spec_run`, `read_from_netcdf`, `swan_as_nc`, `lambda_min`, `lambda_max`, `n_k`, `fetch` | Select SWAN or WW3 and a compatible input representation. |
| SAR spectra | `spec_samp`, `SAR_spectra_lambda_max`, `SAR_spectra_looks`, `SAR_spectra_noise`, `compress_icsm` | Finer sampling and full ICSM products can substantially increase runtime and storage. |

See [`fwd_params_template.cfg`](../PAR/fwd_params_template.cfg) for the full current set.

## Inversion configuration

| Purpose | Common settings | Notes |
| --- | --- | --- |
| Paths | `fwd_model_dir`, `run_name`, `mission_config_file`, `fwd_config_file`, `lut_directory`, `lut_pattern` | The run name identifies the forward output directory. The current `read_lut` implementation does not yet honor the configured LUT path. |
| Retrieval mode | `pol` | `M`, `m`, or `dual`; input products and LUT must support the selected mode. |
| Prior and uncertainty | `sigma_norm0`, `sigma_imacs`, `sigma_nrcs_db`, `sigma_dop` | `sigma_dop` is accessed by retrieval code but missing from the checked-in template. |
| Weights | `weight_nrcs`, `weight_imacs`, `weight_dop` | `weight_dop` is accessed by retrieval code but missing from the checked-in template. |
| Pyramid and thresholds | `pyramid_factor`, `threshold_cost`, `threshold_nrcs`, `filter_nrcs_length` | Template pyramid factors are `[10, 1]`. |
| L1c conditioning | `filter_l1c`, `filt_cutoff`, `filt_macs`, `filt_dop` | Disabled by the checked-in template. |
| LUT interpolation | `duvec`, `dinc`, `diwa` | The implementation currently reads `duv`, not `duvec`, for Cartesian wind spacing. |
| Output | `save_residuals` | Controls whether residual and cost diagnostics are added to L2. |

See [`inv_params_template.cfg`](../PAR/inv_params_template.cfg). Resolve the inversion limitations listed in [Inversion](inversion.md#current-limitations) before attempting a full run.

## Template workflow

1. Copy the relevant template into a project or data directory outside the repository.
2. Set data, mission, run, and output paths.
3. Check that the scene reader, spectrum format, mission configuration, and requested products agree.
4. For inversion, verify that all expected L1 products and the GMF are available and that every parameter accessed by retrieval code is present.
5. Keep a copy of the exact configuration used with the run outputs for reproducibility.
