# Inversion

The inversion estimates wind and surface currents from L1 observations using a geophysical model function (GMF) lookup table. It writes Level-2 (L2) NetCDF output and a PDF report.

## Launch

Use either the CLI or the inversion call in [`RUN_SWB_MAIN.py`](../stereoid/RUN_SWB_MAIN.py):

```sh
harmulator_inv /path/to/inv_params.cfg
```

Both routes call `stereoid.oceans.run_scenario.run_inversion(config_path)`. The checked-in launcher currently has an inversion call active with a site-specific example path; replace it in a project-local copy. See [Running Stereoid](running.md).

## Required inputs

An inversion run expects a run directory with compatible L1b and L1c products, a mission configuration, a linked forward configuration, and a GMF LUT. The inversion configuration identifies the run name and paths, selects polarization, and sets retrieval weights, uncertainties, filters, and thresholds. See the [`inversion template`](../PAR/inv_params_template.cfg) and [Configuration](configuration.md).

## Processing sequence

1. `read_inv_config` loads inversion settings and derives mission and run-directory values. The orchestration also loads the linked forward configuration.
2. `read_L1_xr` loads NRCS (or covariance in dual-pol mode), Doppler, MACS, and cutoff data from the run's `L1b/` and `L1c/` folders. It resamples L1c fields to the L1b grid and applies configured filtering if enabled.
3. `read_lut` loads and normalizes the GMF. `prepare_lut` converts the polar wind-speed/direction grid to Cartesian wind components and interpolates incidence and inverse-wave-age axes.
4. The initial wind prior is read from `input_scene/input_scene.nc` if present. Otherwise, the scene is regenerated from the linked forward configuration. If needed, the prior scene is interpolated to the L1 grid.
5. `build_geometry` constructs Sentinel-1 and companion observation geometries. `retrieve_wind` performs the configured coarse-to-fine/pyramidal retrieval, estimating wind, wave Doppler, costs, and residuals.
6. `retrieve_tsc` subtracts modeled wave Doppler from observed Doppler and solves for eastward and northward current components.
7. `save_L2` writes the L2 fields and optional residuals. `write_report_inv` creates the PDF report.

The retrieval helpers and their argument/return contracts are indexed in the [Function Reference](function-reference.md).

## Current limitations

The checked-in inversion template and implementation need attention before they can be used as a portable run configuration:

- `read_lut` currently opens a hard-coded LUT path rather than using `lut_directory` and `lut_pattern`. The configured LUT path therefore does not control which file is read.
- The retrieval accesses `sigma_dop` and `weight_dop`, but these parameters are absent from the checked-in inversion template. They must be supplied for the code path to have those attributes.
- `prepare_lut` reads `duv` (defaulting to `0.25`) for the Cartesian wind grid spacing, while the template defines `duvec`. Confirm the intended option name before relying on the template's `duvec` value.

These are implementation/configuration caveats, not merely documentation steps. A successful `harmulator_inv --help` only verifies CLI startup; a full inversion requires compatible product files and a corrected/complete configuration and LUT path.

## Outputs

The L2 NetCDF product is written under the run directory's `L2/` folder. With `save_residuals=True`, it includes retrieval residual/cost fields in addition to wind and current estimates. The inversion report is named `swb_report_inv_*.pdf` in the run directory.
