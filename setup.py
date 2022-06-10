import setuptools
import logging
import os
logger = logging.getLogger()
handler = logging.StreamHandler()
handler.setLevel(logging.DEBUG)
logger.addHandler(handler)
logger.setLevel(logging.INFO)

__package_name__ = "stereoid"
project_dir = os.path.dirname(__file__)
readme_file = os.path.join(project_dir, 'README')
package_dir = os.path.join(project_dir, __package_name__)

with open("README.rst", "r") as fh:
    long_description = fh.read()

requirements = []
with open('requirements.txt', 'r') as f:
    lines = [x.strip() for x in f if 0 < len(x.strip())]
    requirements = [x for x in lines if x[0].isalpha()]


optional_dependencies = {'plot': ['matplotlib', ],
                         'carto': ['matplotlib', 'cartopy'],
                         'spectra': ['wavespectra',]
                         }

cmds = ['harmulator_fwd = {}.cli:run_harmony_fwd'.format(__package_name__),
        'partition_swan = {}.cli:partition_swan'.format(__package_name__),
        'compute_lut = {}.cli:compute_lut'.format(__package_name__),
        'harmulator_inv = {}.cli:run_harmony_inv'.format(__package_name__),
        'convert_to_netcdf = {}.cli:convert_to_netcdf'.format(__package_name__),
        ]

setuptools.setup(
    name=__package_name__,
    version="0.2",
    author="Paco Lopez Dekker",
    author_email="F.LopezDekker@tudelft.nl",
    description="The stereoid tools for the Harmony mission.",
    long_description=long_description,
    long_description_content_type="text/x-rst",
    url="https://gitlab.tudelft.nl/drama/stereoid",
    packages=setuptools.find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering",
    ],
    install_requires=requirements,
    entry_points={'console_scripts': cmds},
    extras_require=optional_dependencies,
    python_requires=">=3.8",
    )
