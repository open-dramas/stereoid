#############################################################
stereoid
#############################################################

Stereoid packages together a set of software tools that are used in the design
and analysis of the Harmony satellite mission, collectively called the Harmony Scientific Workbench (SWB).

**Documentation:** the user manual, with guides for running the forward model
and inversion, data interfaces, and a page for every function, is in the
`project wiki <https://github.com/open-dramas/stereoid/wiki>`_.

=======================================================
Setting up your development environment to run stereoid
=======================================================

Easiest solution: download mamba python package manager (see https://mamba.readthedocs.io/en/latest/installation/mamba-installation.html). 
Create a new environment using:

``mamba env create -f swb-setup.yml``

Ensure that the drama package is installed (https://github.com/open-dramas/drama). Then run the following commands:

``cd /path/to/drama
git switch develop
pip install -e .``

and

``cd /path/to/stereoid
git switch develop
pip install -e .``

stereoid is now ready to run! For users who wish to use virtual environments, see the instructions below. 

Setup using virtual environments
--------------------------------

Setting up a virtual environment and running "``pip install .``" should automatically fetch and install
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

===================
User manual and API
===================

Browse the user manual in the
`project wiki <https://github.com/open-dramas/stereoid/wiki>`_. It
covers setup, the forward model, inversion, configuration, data interfaces,
and the function reference.