# Inversion Interfaces

What `run_inversion` reads and writes. Shared conventions (grid, vector components, `sat`/`pol` labels, angles, units) are on the [Interfaces](interfaces.md) page.

## Input data structure

The inversion works on a forward-model run directory, `<fwd_model_dir>/<run_name>`, plus a GMF lookup table (LUT):

| Input | Configuration keys | Format |
| --- | --- | --- |
| L1b and L1c products | `fwd_model_dir`, `run_name` | NetCDF, as written by the forward model |
| Linked forward configuration | `fwd_config_file` (default `<run_dir>/cfg/fwd_params.cfg`) | `.cfg` |
| Mission configuration | `mission_config_file` (default `<run_dir>/cfg/mission_config.cfg`) | `.cfg` |
| Wind prior | none; read from the run directory | NetCDF |
| GMF lookup table | `lut_directory`, `lut_pattern` | NetCDF |
| Doppler-ratio LUT (dual-pol only) | `dop_lut_file` | NetCDF |

### L1 products

`read_L1_xr` opens the first file in each folder whose name starts with the prefix below. Keep one set of products per run directory.

| Folder | Prefix | Used for | Needed when |
| --- | --- | --- | --- |
| `L1b/` | `NRCS` | `nrcs` | `pol = M` or `m` |
| `L1b/` | `COV` | `nrcs`, `cov_r`, `cov_i` | `pol = dual` |
| `L1b/` | `GDC` | `dop` | always |
| `L1c/` | `cut_off` | `cutoff` (or `cut_off`) | always |
| `L1c/` | `MACS` | `rmacs`, `imacs` (or a compound `macs` with fields `r`/`i`) | always |

The products must follow the [forward-model output structure](interfaces-forward-model.md#output-data-structure): dimensions `(az, grg, sat, pol)` with `sat = S1, HA, HB` and `pol = m, M`, and coordinates `latitude`, `longitude` and `inc`. The inversion reads only `L1b/`, which the forward model writes only when `noise = True`, so the forward run must have noise enabled. ICSM spectra are not used.

On reading:

- **Resampling:** the L1c cut-off and MACS fields are linearly resampled to the L1b grid, after optional Gaussian filtering (`filter_l1c`, `filt_cutoff`, `filt_macs`).
- **MACS:** combined into a complex `macs`.
- **Ordering:** dimensions are reordered to `(az, grg, sat, pol)` and the `sat`/`pol` labels are sorted.
- **Renaming:** `latitude`/`longitude` are renamed to `lat`/`lon`.
- **`no_iwa = 1`:** the cut-off is set to zero, so the inverse wave age is not estimated.

### Wind prior

The first guess for wind speed and direction comes from `<run_dir>/input_scene/input_scene.nc`, which needs `wnd_u`, `wnd_v` (U10S) and `phi_r` on `(az, grg)`, in the radar frame. If that file is missing, the scene is re-read using the linked forward configuration. If the prior and L1 grids differ in size, the prior is interpolated onto the L1 `az`/`grg` coordinates.

To run without an informative prior, make `sigma_norm0` large.

### GMF lookup table

`<lut_directory>/<lut_pattern>` is a NetCDF LUT produced by `compute_lut` (aggregated as `lut_<date>_companion<dau>km.nc`). Its dimensions as stored, and the names `read_lut` gives them:

| Stored dimension | Units | Renamed to | Notes |
| --- | --- | --- | --- |
| `inc` | rad | `incidence` | Converted to degrees |
| `wnd_dir` | rad | `wind_direction` | Converted to degrees; relative to the radar frame |
| `wnd_speed` | m/s | `wind_norm` | |
| `iwa` | | `iwa` | Inverse wave age |
| `sat` | | `sat` | `S1`, `HA`, `HB` |
| `pol` | | `pol` | `m`, `M` |

| Stored variable | Used for |
| --- | --- |
| `nrcs` | NRCS term; single-pol runs drop `cov_r`, `cov_i` and `nrcs_bragg` |
| `cov_r` | Covariance term in dual-pol runs (`cov_i` is dropped) |
| `dop` | Wave-Doppler model |
| `rmacs`, `imacs` (or complex `macs`) | Turned into `macs_ratio = imag / real` |
| `cutoff` | Renamed to `cut_off`; used to select the inverse wave age |

`prepare_lut` then converts the speed/direction axes to Cartesian wind components with spacing `duv` (m/s), and interpolates incidence and inverse wave age to steps `dinc` (degrees) and `diwa`. The LUT must be computed for the same mission configuration, companion separation and transmit polarization as the L1 data.

The orbit direction may differ. The LUT files carry an `ascending` attribute (1 or 0; assumed ascending if absent), and when it differs from the scene's, `prepare_lut` mirrors the LUT in azimuth with the companions exchanged and the sign of `cov_r` (renamed `cov`) reversed. This needs a `w_v` grid symmetric about zero. The mirror is exact to within about 0.1 degrees in the companion geometry.

### Doppler-ratio LUT (dual-pol)

With `pol = dual`, the wave Doppler is separated using the two companion channels. This needs `dop_lut_file`, a NetCDF file with:
- `k_r_median` and `k_s_median`, the Doppler ratios of the regular (Bragg) and scalar scattering components;
- dimensions `incidence`, `fetch` (m) and `sat` (with `HA`, `HB`), and optionally `wind_speed` (m/s) for `k_s_median`.

The table is sampled at the nearest grid point, and query points outside it are clipped to its range. The NRCS components and the Doppler of both channels are first smoothed with a Gaussian of full width at half maximum `dual_pol_filter_fwhm` pixels (default 2).

## Output data structure

### L2 product

`L2/L2_{scenario}_{spec_run}_{run_name}_{dau:03d}.nc`. `scenario` and `spec_run` come from the linked forward configuration, `run_name` from the inversion configuration, and `dau` is the companion separation in km. It is written with the default `netCDF4` engine, uncompressed.

**Coordinates**: `az`, `grg` (m), `latitude`, `longitude` (degrees) and `phi_r` on `(az, grg)`, plus `sat = S1, HA, HB` for the per-satellite residuals.

**Variables** (always written):

| Variable | Dims | Description |
| --- | --- | --- |
| `wnd_u`, `wnd_v` | `(az, grg)` | Retrieved wind, m/s, radar frame (`u` along `grg`, `v` along `az`). Always U10S, also when the input scene wind was U10 |
| `tsc_u`, `tsc_v` | `(az, grg)` | Retrieved total surface current, m/s, radar frame |
| `vorticity`, `divergence` | `(az, grg)` | Vorticity and divergence of the retrieved current, divided by the Coriolis frequency |
| `j1a` | `(az, grg)` | NRCS cost at the solution |
| `j1b` | `(az, grg)` | MACS cost |
| `j1c` | `(az, grg)` | Doppler cost |
| `j1d0` | `(az, grg)` | Prior (wind first guess) cost |

The costs are from the final pyramid level. Pixels whose costs exceed `threshold_cost` are set to NaN in the wind and wave-Doppler fields.

**With `save_residuals = True`**:

| Variable | Dims | Description |
| --- | --- | --- |
| `u0_err`, `v0_err` | `(az, grg)` | Retrieved minus prior wind components, m/s |
| `nrcs_err` | `(az, grg, sat)` | LUT minus observed NRCS |
| `dop_err` | `(az, grg, sat)` | LUT minus observed Doppler, Hz |
| `macs_err` | `(az, grg, sat)` | LUT minus observed MACS |
| `coff_err` | `(az, grg, sat)` | LUT minus observed cut-off, m |
| `wave_dop` | `(az, grg, sat)` | Modelled wave Doppler at the solution, Hz |

**With `pol = dual`**:

| Variable | Dims | Description |
| --- | --- | --- |
| `nrcs_bragg` | `(az, grg, sat)` | Regular (Bragg) NRCS component |
| `nrcs_s` | `(az, grg, sat)` | Scalar (non-Bragg) NRCS component |
| `nrcs_Mm` | `(az, grg, sat)` | Cross-polar NRCS component |
| `wave_dop_dp` | `(az, grg, sat)` | Wave Doppler from the dual-pol decomposition, Hz; used for the current retrieval in dual-pol runs |

**Global attributes**: `dau`, `run_name`, `wind_type` (`U10s`), `created_time`, `description`.

The current is retrieved by subtracting the wave Doppler from the observed Doppler in the `M` channel and solving the linear Doppler geometry for `tsc_u`, `tsc_v`. In dual-pol runs, only the companions are used. The wind is retrieved and stored as U10S.

### Report

`swb_report_inv_*.pdf` in the run directory compares the retrieved wind and current with the input scene.
