# Running Stereoid

## Environment

Follow the repository [setup instructions](../README.rst#setting-up-your-development-environment-to-run-stereoid). Stereoid depends on the `drama` package; install it in the same Python environment as Stereoid. Optional SWAN ASCII reading requires `wavespectra`.

Install Stereoid in editable mode from the repository root when developing:

```sh
python -m pip install -e .
```

The command-line entry points are registered by [`pyproject.toml`](../pyproject.toml). After installation, invoke them from the activated environment.

## Launch methods

### Forward model

```sh
harmulator_fwd /path/to/fwd_params.cfg
```

This calls `stereoid.oceans.run_scenario.run_stereoid_fwd`.

### Inversion

```sh
harmulator_inv /path/to/inv_params.cfg
```

This calls `stereoid.oceans.run_scenario.run_inversion`.

### Script launcher

[`RUN_SWB_MAIN.py`](../stereoid/RUN_SWB_MAIN.py) is an editable launcher template. Copy it to a project directory outside the Git checkout, update the configuration path for the workflow, and uncomment the matching call. The checked-in script currently has an inversion call active and the forward and LUT calls commented out. Run the project-local copy using the installed environment:

```sh
python /path/to/project/RUN_SWB_MAIN.py
```

For both forward and inversion, the script call and corresponding CLI command enter the same orchestration function. See [Forward Model](forward-model.md) or [Inversion](inversion.md) for what happens after launch.

## Other registered commands

- `compute_lut /path/to/lut_params.cfg` runs the LUT workflow.
- `partition_swan /path/to/params.cfg [--partition]` is intended for preparing smaller SWAN test datasets. Check the current implementation before relying on it; the CLI currently dispatches this command through an obsolete function path.
- `convert_to_netcdf INPUT_FILE [PARAMS_FILE]` is a legacy conversion command. Its implementation references APIs that are not currently present, so it should not be considered supported without repair and testing.

The `--debug` option is accepted by the forward, inversion, and LUT commands.
