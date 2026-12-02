# Configuration

Stereoid uses `.cfg` files parsed by `drama.io.cfg.ConfigFile`. Begin with a template under [`PAR/`](../PAR/) and keep run-specific copies, paths, and outputs outside the Git checkout.

## Forward configuration

The main forward settings are grouped here by purpose:

| Purpose | Common settings | Notes |
| --- | --- | --- |
| Paths | `main_path`, `mission_config_file`, `scene_file`, `spec_file` | Replace every placeholder with a path available to the run environment. |
| Run/output | `run_name`, `l1_variables`, `noise`, `save_input_scene`, `save_intermediate_vars`, `save_report` | `l1_variables` controls which L1b/L1c products are generated. |
| Mission | `mode`, `inc_near`, `txpol`, `rxpolbase`, `rx_cpc_name`, `rx_ipc_name` | Must match the mission configuration and performance data. |
| Scene | `model_reader`, `scenario`, `sizeaz`, `sizer`, `rot_angle`, `l1_resolution`, `ascending`, `wind_is_u10s` | Reader-specific options determine crop and track handling. `ascending` (default `True`) sets the companion geometry for every reader. `wind_is_u10s` says whether the scene wind is U10S (default) or U10; the retrieved L2 wind is always U10S. The `wv_mode_ifremer` reader also takes the optional `wv_time_range`. |
| Spectrum | `spec_model`, `spec_run`, `lambda_min`, `lambda_max`, `n_k`, `fetch` | Select SWAN or WW3 and a compatible input representation. The SWAN-only options `swan_as_nc` (default `True`) and `read_from_netcdf` (default `False`) are left out of the template; set them only to change the SWAN input format. |
| SAR spectra | `spec_samp`, `SAR_spectra_lambda_max`, `SAR_spectra_looks`, `SAR_spectra_noise`, `compress_icsm` | Finer sampling and full ICSM products can substantially increase runtime and storage. |

See [`fwd_params_template.cfg`](../PAR/fwd_params_template.cfg) for the full current set. For Sentinel-1 wave mode imagettes, start from [`fwd_params_wv_mode_ifremer_template.cfg`](../PAR/fwd_params_wv_mode_ifremer_template.cfg) (see [Forward Model](forward-model.md#sentinel-1-wave-mode-imagettes)).

## Inversion configuration

| Purpose | Common settings | Notes |
| --- | --- | --- |
| Paths | `fwd_model_dir`, `run_name`, `mission_config_file`, `fwd_config_file`, `lut_directory`, `lut_pattern` | The run name identifies the forward output directory. The LUT is `lut_pattern` in `lut_directory`. |
| Retrieval mode | `pol` | `M`, `m`, or `dual`; input products and LUT must support the selected mode. |
| Prior and uncertainty | `sigma_norm0`, `sigma_imacs`, `sigma_nrcs_db`, `sigma_dop` | Standard deviations used in the cost function. |
| Weights | `weight_nrcs`, `weight_imacs`, `weight_dop` | Weights of each observable, in the order `S1`, `HA`, `HB`. |
| Dual-pol | `dop_lut_file`, `dual_pol_filter_fwhm` | Only used with `pol = dual`. `dual_pol_filter_fwhm` (default 2 pixels) is the full width at half maximum of the Gaussian filter on the Doppler and NRCS components. |
| Current gradients | `filt_tsc_grad`, `sigma_tsc_grad` | Filter (`tv` or `gaussian`) and its strength for the vorticity and divergence. |
| Pyramid and thresholds | `pyramid_factor`, `threshold_cost`, `threshold_nrcs`, `filter_nrcs_length` | Template pyramid factors are `[10, 1]`. |
| L1c conditioning | `filter_l1c`, `filt_cutoff`, `filt_macs`, `filt_dop` | Disabled by the checked-in template. |
| LUT interpolation | `duv`, `dinc`, `diwa` | Wind (m/s), incidence (degrees) and inverse-wave-age spacing of the prepared LUT. |
| Output | `save_residuals` | Controls whether residual and cost diagnostics are added to L2. |

See [`inv_params_template.cfg`](../PAR/inv_params_template.cfg).

The orbit direction, mission configuration and L1 resolution are taken from the linked forward configuration.

## LUT configuration

| Purpose | Common settings | Notes |
| --- | --- | --- |
| Run | `main_path`, `date`, `nprocessor`, `l1_variables` | `nprocessor` worker processes are used. `l1_variables` selects `l1b` (NRCS, Doppler) and/or `l1c` (MACS, cut-off). |
| Mission | `mission_config_file`, `rx_cpc_name`, `mode`, `txpol`, `rxpolbase`, `ascending` | The ATI baseline is derived from the `rx_cpc_name` section. `ascending` is stored in the LUT, see [Inversion interfaces](interfaces-inversion.md#gmf-lookup-table). |
| Sweep | `lut_wind_range`, `lut_iwa_range`, `lut_incidence_range` | Wind speed, inverse wave age and ground-range extent. |

See [`lut_params_template.cfg`](../PAR/lut_params_template.cfg).

## Template workflow

1. Copy the relevant template into a project or data directory outside the repository.
2. Set data, mission, run, and output paths.
3. Check that the scene reader, spectrum format, mission configuration, and requested products agree.
4. For inversion, verify that all expected L1 products and the GMF are available and that every parameter accessed by retrieval code is present.
5. Keep a copy of the exact configuration used with the run outputs for reproducibility.
