# Interfaces

These pages describe the data that goes into and comes out of each workflow: which files are read, which variables they must contain, the units and conventions the code assumes, and the layout of the products it writes.

- [Forward model interfaces](interfaces-forward-model.md): input scene, wave spectra, and radar-performance files; L1b and L1c products.
- [Inversion interfaces](interfaces-inversion.md): L1 products, prior scene, and GMF lookup tables; L2 product.

Everything is exchanged as NetCDF and read with `xarray`, except for the California MATLAB scene, SWAN ASCII spectra, and the radar-performance pickles. Configuration files use the `drama.io.cfg.ConfigFile` format described in [Configuration](configuration.md).

## Run directory

Both workflows share one run directory, `<main_path>/RESULTS/<run_name>` for the forward model and `<fwd_model_dir>/<run_name>` for the inversion. Point `fwd_model_dir` at `<main_path>/RESULTS` so they match.

```text
<run_name>/
├── cfg/
│   ├── fwd_params.cfg          forward configuration used for the run
│   └── mission_config.cfg      copy of the mission configuration
├── input_scene/
│   └── input_scene.nc          wind/current scene on the L1 grid
├── intermediate/               noise-free L1b products (prefix nonoise_)
├── L1b/                        L1b products with instrument noise
├── L1c/                        SAR spectra, MACS and cut-off
├── L2/                         retrieved wind and current
├── swb_report_fwd_*.pdf
└── swb_report_inv_*.pdf
```

Product file names end in a common pattern, `{scenario}_{spec_run}_{run_name}_{dau:03d}.nc`, where `dau` is the along-track companion separation in km. The inversion opens the first file in `L1b/` and `L1c/` with the expected prefix, so keep one set of products per run directory.

## Conventions shared by all products

### Grid

Gridded fields are stored on `(az, grg)`:

| Coordinate | Meaning | Units |
| --- | --- | --- |
| `az` | Azimuth (along-track) position of the pixel | m |
| `grg` | Ground-range (cross-track) position of the pixel | m |
| `latitude`, `longitude` | Geographic position of each pixel, on `(az, grg)` | degrees |

For the `swath` scene reader, `az` and `grg` start at 0 at the first swath sample. For the other readers they are the crop window given by `sizeaz` and `sizer` in the rotated scene, sampled at `l1_resolution`.

### Vector components

Wind and current vectors are stored as components in the radar frame, not east/north:

- `*_u` is the component along increasing `grg` (ground range, away from the radar).
- `*_v` is the component along increasing `az` (azimuth).

Directions such as `wnd_dir` are `atan2(v, u)` in radians, measured from the `+grg` axis towards the `+az` axis. Geographic east/north components are rotated into this frame when the scene is read (see [Forward model interfaces](interfaces-forward-model.md#scene-file)).

### Satellites and polarizations

| Dimension | Values | Meaning |
| --- | --- | --- |
| `sat` | `S1`, `HA`, `HB` | Sentinel-1 (transmitter and monostatic receiver), the leading Harmony companion, and the trailing companion |
| `pol` | `m`, `M` | The minor (`m`) and major (`M`) polarization channels. For `S1` with `txpol = V`, `M` is VV and `m` is VH. For `HA`/`HB` they are the channels of the companion's receive basis (`rxpolbase`, default `mM`) |

### Angles

| Name | Dims | Meaning |
| --- | --- | --- |
| `inc` | `(grg, sat)` | Incidence angle of each receiver, radians |
| `phi_s` | `(grg, sat)` | Bistatic (squint) angle of the receiver, radians, right-handed: `HA`, looking backwards, is negative. Zero for `S1` |
| `phi_s_me` | `(grg, sat)` | Squint angle of the monostatic-equivalent geometry, radians, right-handed |
| `phi_r` | `(az, grg)` | Orientation of the grid: azimuth angle of the Sentinel-1 ground-range vector, radians, right-handed, wrapped to [-π, π). For rotated scenes it is `-rot_angle` |

### Units

| Quantity | Units |
| --- | --- |
| NRCS and its standard deviation | linear (not dB) |
| Doppler | Hz |
| Wind, current | m/s |
| Wavenumbers `kx`, `ky` | rad/m |
| Cut-off | m |
