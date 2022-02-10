import setuptools

with open("README.rst", "r") as fh:
    long_description = fh.read()

setuptools.setup(
    name="stereoid",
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
    install_requires=[
        "numpy>1.15",
        "scipy",
        "numexpr>=2.7",
        "matplotlib",
        "netcdf4",
        "xarray",
        "numba",
        "drama==0.2",
        "ipympl",
    ],
    python_requires=">=3.8",
)
