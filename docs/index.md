# Stereoid Help

Stereoid is the Harmony Scientific Workbench for preparing ocean scenes, simulating radar observations, and retrieving wind and surface-current fields. This guide is organized as a small repository wiki: each page is Markdown and can be read directly in the repository browser.

## Start here

- [Running Stereoid](running.md): environment, launch methods, and where to put run configurations.
- [Forward Model](forward-model.md): inputs, processing stages, configuration options, and outputs.
- [Inversion](inversion.md): required products, retrieval stages, settings, and current caveats.
- [Configuration](configuration.md): key parameters and template guidance.
- [Function Reference](function-reference.md): entry points and links to the documented implementation.

## Workflows at a glance

### Forward model

<img src="images/L1_flowchart.jpg" alt="Forward model processing chain" width="60%">

### Retrieval

<img src="images/L2_flowchart.jpg" alt="Retrieval processing chain" width="60%">

The CLI and `RUN_SWB_MAIN.py` are alternate launchers. For a given workflow they call the same orchestration function, so the computational path is the same.

## Configuration templates

Start from the templates under [`PAR/`](../PAR/):

- [`fwd_params_template.cfg`](../PAR/fwd_params_template.cfg)
- [`fwd_params_wv_mode_ifremer_template.cfg`](../PAR/fwd_params_wv_mode_ifremer_template.cfg) (Sentinel-1 wave mode imagettes)
- [`inv_params_template.cfg`](../PAR/inv_params_template.cfg)
- [`lut_params_template.cfg`](../PAR/lut_params_template.cfg)

Copy a template to a project directory that is not version-controlled, then replace its placeholder paths and run-specific values. Do not store site-specific data paths in the checked-in templates.
