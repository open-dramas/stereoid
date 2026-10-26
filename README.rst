#############################################################
stereoid
#############################################################

Stereoid packages together a set of software tools that are used in the design
and analysis of the Harmony satellite mission, collectively called the Harmony Scientific Workbench (SWB).

**Documentation:** the user manual, with guides for running the forward model
and inversion, data interfaces, and a page for every function, is in the
`project wiki <https://gitlab.tudelft.nl/drama/stereoid/-/wikis/home>`_.

=======================================================
Setting up your development environment to run stereoid
=======================================================

Easiest solution: download mamba python package manager (see https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html). 
Create a new environment using:

``mamba env create -f swb-setup.yml``

Ensure that the drama package is installed (https://gitlab.tudelft.nl/drama/drama). Then run the following commands:

``cd /path/to/drama
git switch develop
pip install -e .``

and

``cd /path/to/stereoid
git switch develop
pip install -e .``

stereoid is now ready to run! For users who wish to use virtual environemnts, see the instructions below. 

Setup using virtual environments
--------------------------------

Setting up a virtualnenvironment and running "``pip install .``" should automatically fetch and install
the necessary packages. Detailed instructions on how to do so follow:

You will need a recent version of Python installed on your system. We suggest
3.12. Once you have Python, you can create a virtual environment so that you can install packages in isolation. You can do
this by running the following command on Unix/macOS:

``python3 -m venv drama-env``

or on Windows:

``py -m venv drama-env``

This will create a folder called "``drama-env``" in the folder where the previous
command was ran. All packages will be installed in this folder. Now to activate
this environment run this on Unix/macOS:

``source drama-env/bin/activate``

or on Windows:

``.\drama-env\Scripts\activate``

Now change to the directory where you have downloaded the stereoid
package to and execute:
``git switch develop
pip install -e .``

The first command switches to the develop branch and the second installs the
package. Make sure that "``pip install -e .``" is ran from the root level of the git
repository, i.e. from the directory where the ``setup.py`` and ``README.rst`` files
are.

After this you can install Jupyter Lab (if you don't already have it)
and start running the Jupyter Notebooks.

================
Running stereoid
================

Browse the user manual in the
`project wiki <https://gitlab.tudelft.nl/drama/stereoid/-/wikis/home>`_. It
covers setup, the forward model, inversion, configuration, data interfaces,
and the function reference.

The stereoid software is controlled via configuration (.cfg) files. Sample cfg files are provided in the "PAR" directory of the stereoid. 
Modify the settings of the "fwd_params" for the forward model, and "inv_params" for the inversion. 
NOTE: it is strongly recommended to save these files in your project directory, i.e. in a location that is not version-controlled. 

One way to run the software is via the ``RUN_SWB_MAIN.py`` launcher template.
Copy it to a project directory outside the Git checkout, then edit the
configuration path and (un)comment the call for the workflow you want to run.
Run your project-local copy directly in your IDE or from a
terminal using the Python environment where stereoid is installed:

``python3 /path/to/project/RUN_SWB_MAIN.py``

Alternatively, run the forward model directly through the command-line entry
point:

``harmulator_fwd /path/to/params_fwd.cfg``

Forward-model flow
------------------

Both launch methods use the same forward-model processing flow:
``harmulator_fwd`` reads the configuration path from the command line, while
the forward-model call in ``RUN_SWB_MAIN.py`` passes its configured path
directly; both call ``stereoid.oceans.run_scenario.run_stereoid_fwd``. The
launcher template currently has its forward call commented out and inversion
active, so select the forward call when using it for a forward run. The template
in ``PAR/fwd_params_template.cfg`` enables noise, all listed L1b and L1c
products, input-scene saving, and report generation. Its paths are placeholders
and must be set in a project-specific configuration before running.

The processing sequence is:

1. ``read_fwd_config`` loads the forward and mission configuration, derives mission values such as the companion separation and radar frequency, and prepares output paths.
2. ``build_geometry`` creates the Sentinel-1 and two companion observation geometries; ``build_performance_file`` loads their radar performance data.
3. ``read_scene`` selects the configured scene reader, crops/resamples the wind and current fields, derives gradients, and saves ``input_scene.nc`` when enabled. The observation geometries are then aligned to the scene swath.
4. The  directional wave spectrum is read. The SWB is compatible with SWAN and WW3 spectra. ``spectrum_short_waves`` prepares the short-wave spectrum and modulation transfer functions.
5. If ``l1_variables`` contains ``COV``, ``NRCS`` and/or ``GDC``, ``backscatter_doppler`` computes noise-free L1b observations. ``save_l1b`` writes these products. With ``noise=True``, ``add_noise`` simulates system errors and ``save_l1b`` writes the noisy products as well.
6. If ``l1_variables`` also contains ``ICSM``, ``MACS`` and/or ``cutoff``, ``make_SAR_spectra`` computes the L1c spectral products and ``save_l1c`` writes them. The template also enables the SAR-spectrum noise option.
7. With ``save_report=True``, ``write_report_fwd`` creates a PDF summary in the run directory.

An existing noise-free intermediate dataset may be reused instead of rerunning
the L1b calculation. ``save_intermediate_vars`` controls writing that full
intermediate dataset; it is disabled in the template. LUT generation and
inversion are separate workflows and are not part of this forward-model run.

Inversion flow
--------------

The inversion can be launched with ``harmulator_inv /path/to/params_inv.cfg``
or with the active inversion call in ``RUN_SWB_MAIN.py``. Both pass the
inversion configuration path to
``stereoid.oceans.run_scenario.run_inversion``, so the processing flow is the
same; the script template currently uses a project-specific example path that
must be replaced. The configuration template is ``PAR/inv_params_template.cfg``.

The processing sequence is:

1. ``read_inv_config`` loads the inversion settings and derives the run directory and mission parameters. ``run_inversion`` loads the linked forward-model configuration for scene metadata and prior wind inputs.
2. ``read_L1_xr`` loads NRCS, Doppler, MACS, and cutoff products from the run's ``L1b`` and ``L1c`` directories. It resamples the L1c fields onto the L1b grid and applies optional filtering.
3. ``read_lut`` loads the geophysical model function (GMF), and ``prepare_lut`` converts its polar wind grid to Cartesian wind components and interpolates incidence and inverse-wave-age axes.
4. The (optional) initial wind prior comes from ``input_scene.nc`` when available. Otherwise, the scene is reread using the linked forward config.
5. ``retrieve_wind`` runs the configured pyramidal retrieval (``[10, 1]`` by default), using the prior and L1 observables to estimate wind, wave Doppler, and residual/cost fields. 
6. ``retrieve_tsc`` solves for the two current components from the residual Doppler.
7. ``save_L2`` writes the retrieved wind, current, and residual fields to the run's ``L2`` directory. The template enables residual saving.
8. ``write_report_inv`` creates the inversion PDF report in the run directory.
