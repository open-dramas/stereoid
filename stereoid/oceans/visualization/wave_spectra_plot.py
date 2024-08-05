"""
Polar Plotting Module
=====================

This module provides functionality to create polar plots of wave spectra using.
It contains a single function, `polar_plot`, which takes in an xarray DataArray containing wave 
spectrum data and produces a polar plot of the normalized spectrum.

Functions
---------
polar_plot(spec_ds: xr.DataArray)
    Plots a polar plot of the wave spectrum from an xarray DataArray. The function sorts the dataset by direction,
    adjusts coordinates to ensure a complete circle, converts frequencies to logarithmic scale, normalizes the spectrum,
    and then creates and returns a polar plot.import numpy as np
"""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

LOG_FACTOR = 1e3
CBAR_TICKS = [1e-2, 1e-1, 1e0]
RADII_FREQ_TICKS_LOG = np.array([0.05, 0.1, 0.2, 0.3, 0.4])


def polar_plot(spec_ds):
    """
    Plots a polar plot of the wave spectrum from an xarray Dataset.

    Parameters
    ----------
    spec_ds : xr.DataArray
        The dataset containing wave spectrum data. It should have dimensions and coordinates including 'direction' and 'frequency'.

    Returns
    -------
    fig : matplotlib.figure.Figure
        The matplotlib figure object.
    ax : matplotlib.projections.polar.PolarAxes
        The polar axes subplot object.
    cf : matplotlib.contour.QuadContourSet
        The contour set created by the contourf function.

    Notes
    -----
    The function assumes that the 'direction' coordinate spans from 0° to 360°. If not, it adjusts the coordinates to close the circle.
    The 'direction' is converted to the "coming from" convention by adding 180°.
    The 'frequency' values are converted to logarithmic scale for plotting purposes.
    The spectrum is normalized before plotting.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> freqs = np.linspace(0.05, 0.5, 100)
    >>> directions = np.linspace(0, 360, 36)
    >>> spectrum = np.random.rand(100, 36)  # Example data with dimensions (frequency, direction)
    >>> spec_ds = xr.Dataset(
    ...     {
    ...         "spectrum": ([frequency", "direction"], spectrum)
    ...     },
    ...     coords={
    ...         "frequency": freqs,
    ...         "direction": directions,
    ...     },
    ... )
    >>> fig, ax, cf = polar_plot(spec_ds)
    >>> plt.show()
    """
    spec_ds = spec_ds.sortby("direction").isel(station=0, time=0)
    # In case the direction does not go all the way from 0° to 360°,
    # add 360° to the coordinates and replicate the values at 0°. This
    # is needed because contourf does not automatically close the
    # circle.
    if spec_ds.direction[0] % 360 != spec_ds.direction[-1] % 360:
        dd = np.diff(spec_ds.direction).mean()
        closure = spec_ds.isel(direction=0)
        closure = closure.assign_coords({"direction": spec_ds.direction[-1] + dd})
        spec_ds = xr.concat((spec_ds, closure), dim="direction")
    # Add 180° to direction to convert it to "coming from" convention
    spec_ds = spec_ds.assign_coords({"direction": np.deg2rad(spec_ds.direction + 180)})
    freq_atrs = spec_ds.frequency.attrs
    # Convert the frequencies to logarithmic values.
    log_freq = np.log10(spec_ds.frequency * LOG_FACTOR)
    log_freq = log_freq.where(np.isfinite(log_freq), 0)
    spec_ds = spec_ds.assign_coords({"frequency": log_freq})
    spec_ds.coords["frequency"] = spec_ds.frequency.assign_attrs(**freq_atrs)
    # Normalise the spectrum.
    spec_ds = (spec_ds - spec_ds.min()) / (spec_ds.max() - spec_ds.min())

    units = spec_ds.frequency.attrs.get("units", "Hz")
    ticks = RADII_FREQ_TICKS_LOG
    ticklabels = [f"{v:g}" for v in ticks]
    ticklabels[-1] = ticklabels[-1] + " " + units
    radii_tick_labels = ticklabels

    dir = spec_ds.direction.to_numpy()
    spec_normalised = spec_ds.to_numpy()

    fig = plt.figure(figsize=(11, 11))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location("N")
    contour_levels = np.logspace(np.log10(0.005), np.log10(1), 14)
    cf = ax.contourf(
        dir,
        log_freq,
        spec_normalised,
        cmap="RdBu_r",
        extend="neither",
        levels=contour_levels,
    )
    cbar = fig.colorbar(cf, label="Normalised Energy Density")
    ax.set_rmax(np.max(log_freq))
    ax.set_rmin(np.min(log_freq))
    cbar.set_ticks(CBAR_TICKS)
    radii_ticks = np.log10(RADII_FREQ_TICKS_LOG * LOG_FACTOR)
    ax.set_rgrids(radii=radii_ticks, labels=radii_tick_labels, angle=22.5)
    return fig, ax, cf
