# Forward Model Interfaces

What `run_stereoid_fwd` reads and writes. Shared conventions (grid, vector components, `sat`/`pol` labels, angles, units) are on the [Interfaces](interfaces.md) page.

## Input data structure

The forward model reads four kinds of input, all located through the [forward configuration](configuration.md#forward-configuration):

| Input | Configuration keys | Format |
| --- | --- | --- |
| Ocean scene (wind, current, optional SST, depth, wave breaking) | `scene_file`, `model_reader`, `wind_is_u10s` | NetCDF, or MATLAB for `California` |
| Directional wave spectrum | `spec_file`, `spec_model` | NetCDF, or SWAN ASCII |
| Mission configuration | `mission_config_file` | `.cfg` |
| Radar-performance files (for `noise = True`) | `main_path`, `rx_cpc_name`, `rx_ipc_name`, `mode` | Python pickles |

### Scene file

The scene supplies the 10 m wind and the total surface current (TSC). `model_reader` selects how the file is read:

| `model_reader` | Format | Required variables | Optional variables | Geometry handling |
| --- | --- | --- | --- | --- |
| `swath` | NetCDF on a regular lat/lon grid, optionally with a `time` dimension | `uwnd`, `vwnd` on `(lat, lon)`; 1-D `lat`, `lon` | `u`, `v` (current), `sst`, `wbt` (wave-breaking fraction), `depth`, `zeta` | Interpolated onto the swath of orbit `orbit_num` (`ascending`, `mode`) at `l1_resolution`, and the vectors are rotated into the radar frame. `time` selects the time step (`%Y-%m-%dT%H:%M`) |
| `Med` | NetCDF on a regular lat/lon grid | `uwnd`, `vwnd` on `(lat, lon)`; 1-D `lat`, `lon` | `u`, `v`, `sst`, `wbt`, `depth` | Resampled to `l1_resolution`, rotated by `rot_angle`, then cropped to `sizeaz` × `sizer` |
| `xarray` | NetCDF already in radar geometry | `uwnd`, `vwnd`, `u`, `v` on `(az, grg)`; `az`, `grg` in m; `lat`, `lon` | `sst` | Used as-is (grid spacing taken from `az`), then cropped to `sizeaz` × `sizer` |
| `California` | MATLAB `.mat` | `u`, `v` (current, staggered C-grid), `su`, `sv` (wind stress, N/m²), `sst`, `oclon_u`, `oclat_u` | | Wind speed from stress as `sqrt(τ / 1.22e-3)`. Resampled, rotated by `rot_angle`, cropped |
| `Ifremer` | Three NetCDF files: MARS-2D, MARS-3D, WaveWatch III | MARS-2D `DELTA_XE`, `U`, `V`; MARS-3D `TEMP`; WW3 `uwnd`, `vwnd`, `hs` | | Regridded to the MARS-2D grid, resampled, rotated, cropped |
| `DALES` | NetCDF (KNMI DALES LES output) | `U10`, `V10`, `w10`, `latitude`, `longitude`, `cross_track` (km) | | Smoothed and decimated, padded with a margin, rotated |
| `wv_mode_ifremer` | WW3 station file, one station per Sentinel-1 WV imagette; also used as `spec_file` | On `station`: `u10`, `v10` (WW3 wind, m/s, eastward and northward), `heading` (along-track direction, degrees clockwise from north), `incidence` (degrees), `swath` (`wv1`, `wv2`), `pol` (`vv`, `hh`), `ascending`, `sar_time`, `lat`, `lon`; `efth` on `(station, freq, dir)` | | Sparse `(n, 2)` grid with one imagette per cell, wv1 and wv2 in separate `grg` columns. Wind and spectrum are rotated by each imagette's heading. No currents. See [Forward Model](forward-model.md#sentinel-1-wave-mode-imagettes) |

**Conventions the readers assume**

- **Wind:** the workbench works with the 10 m stress-equivalent wind, U10S, which is relative to the moving sea surface. Set `wind_is_u10s = True` (the default) when the scene wind is U10S. Set `wind_is_u10s = False` when it is the 10 m wind U10; it is then converted on read with U10S = U10 − TSC. The L2 wind is always U10S (see [Inversion interfaces](interfaces-inversion.md#l2-product)). The `California` reader derives its wind from wind stress, which gives U10S, so use `wind_is_u10s = True` with it.
- **Vector components:** components in lat/lon inputs are geographic: `u`/`uwnd` eastward and `v`/`vwnd` northward, in m/s. With `rot_angle = 0` the scene is used unrotated, so `az` runs north and `grg` runs east. A non-zero `rot_angle` (degrees, counter-clockwise) rotates both the grid and the vectors.
- **Missing currents:** when `u`/`v` are absent, the `swath` and `Med` readers set the current to zero. The `wv_mode_ifremer` reader always uses zero current.
- **Land and low-wind masking:** after reading, every pixel with current magnitude below `1e-6` m/s is treated as land, and every pixel with wind speed below 2 m/s is masked. Masked pixels are NaN in all products. A scene without currents is therefore masked entirely; if you have no current data, use a small non-zero current. The `wv_mode_ifremer` reader is exempt from the land mask, because its imagettes are over the open ocean; its low-wind cells are still masked.
- **Interior currents and gradients:** interior currents (a 3 × 3 smoothed TSC) and current gradients are derived from the TSC on the `l1_resolution` grid.

### Wave spectrum

`spec_model` selects the long-wave spectrum source. Both sources end up as an `xarray.Dataset` with `efth` in m² Hz⁻¹ deg⁻¹, frequency `freq` in Hz and direction `dir` in degrees in the nautical convention.

**WW3** (`spec_model = WW3`): NetCDF file `spec_file`.

| Item | Expected |
| --- | --- |
| Variable | `efth` in m² Hz⁻¹ rad⁻¹ (WAVEWATCH III default), converted to per degree on read |
| Coordinates | `freq` (Hz), `dir` (degrees, oceanographic: direction waves travel towards); converted to nautical by adding 180° |
| Spatial layout | Either a regular grid with `lat`, `lon` dimensions (the nearest spectrum is used for each pixel), or a `station` dimension with `lat`, `lon` coordinates (interpolated from the 3 nearest stations). With the `wv_mode_ifremer` reader, each cell uses its own station |
| Time | If `time` has more than one value, the step given by the `time` key (`%Y-%m-%dT%H:%M`) is selected |
| Rotation | Directions are rotated by `rot_angle`, by the mean swath rotation for the `swath` reader, or per cell by the imagette heading for the `wv_mode_ifremer` reader |

**SWAN** (`spec_model = SWAN`): `spec_file` is SWAN output read as NetCDF (`swan_as_nc = True`, the default) or as SWAN ASCII via the optional `wavespectra` package (`swan_as_nc = False`). With `read_from_netcdf = True` (default `False`), a pre-cropped NetCDF file in `swan_dir` is used instead, named `<spec_file stem>_x_<rmin>_<rmax>_y_<azmin>_<azmax>.nc` with bounds in km.

| Item | Expected |
| --- | --- |
| Variable | `efth` on `(time, site, freq, dir)`, in m² Hz⁻¹ deg⁻¹, nautical direction convention |
| Site positions | `lon` and `lat` hold the local Cartesian position of each site in metres: `lon` is ground range and `lat` is azimuth, on the same grid as the scene. Sites are cropped to `sizer` and `sizeaz` |
| Site ordering | Sites must be on the scene grid at `l1_resolution`, ordered row-major: site index `i_az * n_grg + i_grg` |
| Time | Only the first time step is used. Spectra that are NaN at the first site rows are replaced by the first valid spectrum |

With any other `spec_model`, no long-wave spectrum is read; the short-wave spectrum then comes from the parameterized models selected by `spec_type_doppler_backscatter` and `spec_type_imacs_cutoff`.

### Mission configuration

`mission_config_file` is a `.cfg` file such as `PAR/Hrmny_2026.cfg`. The forward model reads:
- the `sentinel` section (transmitter, including carrier frequency `f0`);
- the receiver sections named by `rx_cpc_name` (dual-antenna companion) and `rx_ipc_name` (ATI companion);
- `formation_primary.dau` (companion separation).

The SAR mode named by `mode` (`IWS` or `WM`) must exist in the file.

### Radar-performance files

With `noise = True`, NESZ and ambiguity performance is loaded from pickles that the `stereoid.sar_performance` tools produce:

```text
<main_path>/RESULTS/SARPERF/<system>/<dau>km/<mode>_NESZ.p
<main_path>/RESULTS/SARPERF/<system>/<dau>km/<mode>_AASR.p
<main_path>/RESULTS/SARPERF/<system>/<dau>km/<mode>_RASR.p
```

`<system>` is `rx_cpc_name`, `rx_ipc_name` and `sentinel` (with `_DBF`/`_SCORE` suffixes when those options are set in the mission file). `<dau>` is `000` for Sentinel-1.

## Output data structure

All products are NetCDF-4 files written with the `h5netcdf` engine, on the grid and conventions described in [Interfaces](interfaces.md#conventions-shared-by-all-products). The `<pattern>` in file names is `{scenario}_{spec_run}_{run_name}_{dau:03d}`.

### Global attributes

Every L1 file carries the same run metadata:

| Attribute | Meaning |
| --- | --- |
| `dau` | Companion separation (m) |
| `scenario`, `spec_run`, `run_name` | Identifiers from the forward configuration |
| `spec_samp` | L1c spectral sampling (pixels per spectrum) |
| `txpol` | Transmit polarization |
| `swell` | Swell flag |
| `spec_type_l1b`, `spec_type_l1c` | Spectrum types used for L1b and L1c |
| `noise` | `1` for products with instrument noise, `0` for noise-free |
| `created_time`, `description` | Creation time (UTC) and a short description |

### L1b products

L1b holds backscatter, Doppler and channel covariance on the `l1_resolution` grid. They are selected by `l1_variables`:

| File | Selected by | Folder |
| --- | --- | --- |
| `COV_<pattern>.nc` | `COV` | `L1b/` (noisy), `intermediate/` with prefix `nonoise_` (noise-free) |
| `GDC_<pattern>.nc` | `GDC` | same |
| `intermediate_vars_nonoise_<pattern>.nc` | `save_intermediate_vars = True` | `intermediate/` |

The noise-free products are always written. The noisy ones are written to `L1b/` only when `noise = True`; the inversion reads from `L1b/`, so it needs a run with noise enabled.

**Coordinates** (all L1b files): `az`, `grg`, `sat`, `pol`, `latitude`, `longitude`, `inc`, `bist_ang`, `phi_s`, `phi_s_me`, `phi_r`. Noisy IWS products may also carry an `azimuth_time` coordinate.

**Variables** (float32, zlib level 6):

| Variable | Dims | File | Description |
| --- | --- | --- | --- |
| `nrcs` | `(az, grg, sat, pol)` | COV | Normalized radar cross section, linear |
| `std_nrcs` | `(az, grg, sat, pol)` | COV | Standard deviation of the NRCS noise (noisy products) |
| `dop` | `(az, grg, sat, pol)` | GDC | Total geophysical Doppler, Hz: `wave_dop + tsc_dop`, plus instrument noise and the clock-synchronization error in noisy products |
| `wave_dop` | `(az, grg, sat, pol)` | GDC | Doppler from wave motion only, Hz |
| `tsc_dop` | `(az, grg, sat)` | GDC | Doppler from the surface current, Hz (zero when `add_current_Doppler = False`) |
| `xdop` | `(az, grg, sat)` | GDC | Doppler of the `m`–`M` cross-channel correlation, Hz: `wave_xdop + tsc_dop`, plus noise in noisy products. Phase relative to the channel covariance |
| `wave_xdop` | `(az, grg, sat)` | GDC | `xdop` from wave motion only, Hz |
| `std_dop` | `(az, grg, sat, pol)` | GDC | Standard deviation of the Doppler noise (noisy products) |
| `xdop_std` | `(az, grg, sat)` | GDC | Standard deviation of the `xdop` noise (noisy products) |
| `cov_r`, `cov_i` | `(az, grg, sat)` | COV | Real and imaginary parts of the `m`–`M` channel covariance, linear |
| `std_cov` | `(az, grg, sat)` | COV | Standard deviation of the covariance noise (noisy products) |
| `q` | `(az, grg)` | all | Wave-breaking fraction |
| `fetch` | `(az, grg)` | all | Fetch estimated from the spectral peak, m (diagnostic only) |

The intermediate dataset additionally holds the scattering components that make up `nrcs` and `dop`:
- `nrcs_bragg`, `nrcs_wb`, and the cross-pol terms `nrcs_wb_cross` and `nrcs_bragg_cross`;
- the monostatic-equivalent `*_me` terms for Bragg, specular, wave-breaking and cross-pol Bragg scattering, for NRCS (`nrcs_*_me`) and Doppler velocity (`dop_vel_*_me`, m/s, each term on its own, not NRCS weighted; Bragg as `dop_vel_bragg_vv_me` and `dop_vel_bragg_hh_me`);
- `k_p` (peak wavenumber) and `Hs` (significant wave height, m).

If a matching `intermediate_vars_nonoise_*` file exists, a later run reuses it instead of recomputing L1b. Likewise, L1c is not recomputed when all requested L1c files exist.

### L1c products

L1c holds the SAR image spectra and the quantities derived from them. Each spectrum covers a block of `spec_samp` pixels, so the `az`/`grg` coordinates are the block centres, coarser than L1b.

With the `wv_mode_ifremer` reader, each cell is one imagette and `az` is the row index. A `station` coordinate on `(az, grg)` gives the imagette's station index in `spec_file`, or -1 for an empty cell.

| File | Selected by | Variables |
| --- | --- | --- |
| `ICSM_<pattern>.nc` | `ICSM` | `cospec_r`, `crspec_r`, `crspec_i` on `(az, grg, sat, pol, kx, ky)` |
| `ICSM_noise_free_<pattern>.nc` | `ICSM` and `save_noise_free_icsm = True` | Same, without spectral noise |
| `MACS_<pattern>.nc` | `MACS` | `rmacs`, `imacs` on `(az, grg, sat, pol)`: real and imaginary parts of the MACS |
| `cut_off_<pattern>.nc` | `cutoff` | `cutoff` on `(az, grg, sat, pol)`: azimuth cut-off wavelength, m |

**Coordinates**:
- the same as L1b, with `az`, `grg`, `latitude` and `longitude` at the block centres;
- `kx` and `ky` in rad/m, centred (FFT-shifted). `kx` is cross-track and `ky` along-track.

The grid spacing in `k` follows from `SAR_spectra_lambda_max`, and the pixel size of the spectra is 5 m × 20 m in IWS (5 m × 5 m in WM).

**Spectra and noise**: `cospec_r` is the image co-spectrum (its imaginary part is not stored), and `crspec_r`, `crspec_i` are the real and imaginary parts of the cross-spectrum. With `SAR_spectra_noise = True`, spectral noise is added for `SAR_spectra_looks` looks.

**ICSM compression** (`compress_icsm = True`, the default):

- Only `kx ≥ 0` is stored, since the other half follows from symmetry.
- Spectra outside the cut-off mask are set to zero, and values are rounded to three significant digits.
- `cospec_r`, `crspec_r` and `crspec_i` are packed as `int16` with `scale_factor`/`add_offset` (`_FillValue = -32768`). `xarray` unpacks them automatically.
- Use `stereoid.oceans.io.read_tools.reconstruct_compressed_icsm(path)` to rebuild the full `kx` range.

With `compress_icsm = False` the spectra are stored as float16 over the full grid.

### Other outputs

| File | Contents |
| --- | --- |
| `input_scene/input_scene.nc` | Written when `save_input_scene = True`:<br>- `wnd_u`, `wnd_v` (always U10S) and `tsc_u`, `tsc_v` on `(az, grg)`, in m/s in the radar frame;<br>- coordinates `latitude`, `longitude`, `phi_r`;<br>- attributes `scenario`, `wind_type` (`U10S`), plus `track` and `ascending` (swath reader) or `rot_angle`;<br>- with the `wv_mode_ifremer` reader: `station` on `(az, grg)` and attributes `ascending` and `station_file`.<br>The inversion uses this file as its wind prior. |
| `cfg/fwd_params.cfg` | The effective forward configuration, including derived values |
| `cfg/mission_config.cfg` | Copy of the mission configuration |
| `swb_report_fwd_*.pdf` | Processing report, when `save_report = True` |
