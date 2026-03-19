#############################################################
stereoid
#############################################################

Stereoid packages together a set of software tools that are used in the design
and analysis of the Harmony satellite mission, collectively called the Harmony Scientific Workbench (SWB).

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

Setup using virtual environemnts
--------------------------------

To be able to run the Jupyter Notebooks and use the modules defined in the
library you will need to install a few dependencies. Setting up a virtual
environment and running "``pip install .``" should automatically fetch and install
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

The stereoid software is controlled via configuration (.cfg) files. Sample cfg files are provided in the "PAR" directory of the stereoid. 
Modify the settings of the "fwd_params" for the forward model, and "inv_params" for the inversion. 
NOTE: it is strongly recommended to save these files in your project directory, i.e. in a location that is not version-controlled. 

The simplest way to run the software is via python, using the file ``RUN_SWB_MAIN.py``. Make a copy of this file in your project directory and modify the paths as needed.  
This can be run directly in your IDE, or via the command line by:

``python3 RUN_SWB_MAIN.py``. 

The package also provides a cli program which runs the scientific workbench forward model. To run, execute:

``harmulator_fwd /path/to/params_fwd.cfg``
