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

![Retrieval processing chain](images/L2_flowchart.jpg)

1. `read_inv_config` loads inversion settings and derives mission and run-directory values. The orchestration also loads the linked forward configuration.
2. `read_L1_xr` loads NRCS (or covariance in dual-pol mode), Doppler, MACS, and cutoff data from the run's `L1b/` and `L1c/` folders. It resamples L1c fields to the L1b grid and applies configured filtering if enabled.
3. `read_lut` loads and normalizes the GMF. `prepare_lut` converts the polar wind-speed/direction grid to Cartesian wind components, interpolates incidence and inverse-wave-age axes, and mirrors the LUT (`mirror_lut_orbit`) when the scene has the other orbit direction.
4. The initial wind prior is read from `input_scene/input_scene.nc` if present. Otherwise, the scene is regenerated from the linked forward configuration. If needed, the prior scene is interpolated to the L1 grid.
5. `build_geometry` constructs Sentinel-1 and companion observation geometries. `retrieve_wind` performs the configured coarse-to-fine/pyramidal retrieval, estimating wind, wave Doppler, costs, and residuals.
6. `retrieve_tsc` subtracts the wave Doppler from the observed Doppler and solves for the ground-range and azimuth current components. `estimate_tsc_gradients` derives vorticity and divergence.
7. `save_L2` writes the L2 fields and optional residuals. `write_report_inv` creates the PDF report.

The retrieval helpers and their argument/return contracts are indexed in the [Function Reference](function-reference.md).

## Outputs

The L2 NetCDF product is written under the run directory's `L2/` folder. With `save_residuals=True`, it includes retrieval residual fields in addition to wind and current estimates. The wind is always U10S. The inversion report is named `swb_report_inv_*.pdf` in the run directory.
