"""
Polar Plotting Module
=====================

This module provides functionality to create polar plots of wave spectra using.
It contains a single function, `polar_plot`, which takes in an xarray DataArray containing wave 
spectrum data and produces a polar plot of the normalized spectrum.

Functions
---------
polar_plot(spec_ds: xr.DataArray)
    Plots a polar plot of the wave spectrum from an xarray DataArray. The function sorts the dataset by dir,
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
        The dataset containing wave spectrum data. It should have dimensions and coordinates including 'dir' and 'freq'.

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
    The function assumes that the 'dir' coordinate spans from 0° to 360°. If not, it adjusts the coordinates to close the circle.
    The 'dir' is converted to the "coming from" convention by adding 180°.
    The 'freq' values are converted to logarithmic scale for plotting purposes.
    The spectrum is normalized before plotting.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> freqs = np.linspace(0.05, 0.5, 100)
    >>> dirs = np.linspace(0, 360, 36)
    >>> spectrum = np.random.rand(100, 36)  # Example data with dimensions (freq, dir)
    >>> spec_ds = xr.Dataset(
    ...     {
    ...         "spectrum": ([freq", "dir"], spectrum)
    ...     },
    ...     coords={
    ...         "freq": freqs,
    ...         "dir": dirs,
    ...     },
    ... )
    >>> fig, ax, cf = polar_plot(spec_ds)
    >>> plt.show()
    """
    pydev_do_not_trace = True
    # spec_ds = spec_ds.sortby("dir").isel(station=0, time=0)
    spec_ds = spec_ds.sortby("dir").isel(lat=65, lon=90)
    # In case the dir does not go all the way from 0° to 360°,
    # add 360° to the coordinates and replicate the values at 0°. This
    # is needed because contourf does not automatically close the
    # circle.
    if spec_ds.dir[0] % 360 != spec_ds.dir[-1] % 360:
        dd = np.diff(spec_ds.dir).mean()
        closure = spec_ds.isel(dir=0)
        closure = closure.assign_coords({"dir": spec_ds.dir[-1] + dd})
        spec_ds = xr.concat((spec_ds, closure), dim="dir")
    # Add 180° to dir to convert it to "coming from" convention
    # spec_ds = spec_ds.assign_coords({"dir": np.deg2rad(spec_ds.dir + 180)})
    freq_atrs = spec_ds.freq.attrs
    # Convert the frequencies to logarithmic values.
    log_freq = np.log10(spec_ds.freq * LOG_FACTOR)
    log_freq = log_freq.where(np.isfinite(log_freq), 0)
    spec_ds = spec_ds.assign_coords({"freq": log_freq})
    spec_ds.coords["freq"] = spec_ds.freq.assign_attrs(**freq_atrs)
    # Normalise the spectrum.
    spec_ds = (spec_ds - spec_ds.min()) / (spec_ds.max() - spec_ds.min())

    units = spec_ds.freq.attrs.get("units", "Hz")
    ticks = RADII_FREQ_TICKS_LOG
    ticklabels = [f"{v:g}" for v in ticks]
    ticklabels[-1] = ticklabels[-1] + " " + units
    radii_tick_labels = ticklabels

    dir = spec_ds.dir.to_numpy()
    spec_normalised = spec_ds.efth.to_numpy()

    freq = spec_ds.freq.values
    dir_grid, f_grid = np.meshgrid(dir, freq)

    fig = plt.figure(figsize=(11, 11))
    ax = plt.subplot(111, polar=True)
    ax.set_theta_direction(-1)
    ax.set_theta_zero_location("N")
    contour_levels = np.logspace(np.log10(0.005), np.log10(1), 14)
    cf = ax.contourf(
        dir,
        freq,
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
    plt.show()
    return fig, ax, cf


def plot_polar_efth(ds, time_index=0, lat=None, lon=None, site=None, plotVec=None, figsize=(8, 6), rad_lims=(0,0.4), vmin=0, vmax=0.2, style=None):
    """
    Creates a polar plot from an xarray dataset with variable 'efth',
    using 'freq' as radial and 'dir' as azimuthal dimension.

    Parameters:
    - ds (xarray.Dataset): Dataset containing 'efth' with 'freq' and 'dir' dimensions.
    - time_index (int): Index along the 'time' dimension to plot.
    - lat (float): Latitude for selecting data (ww3 spec).
    - lon (float): Longitude for selecting data (ww3 spec).
    - site (int): Site index for selecting data (swan spec).
    - style (string): 'nautical', 'oceanographic' or other (standard trigonometric by default). 
    
    """

    efth = ds['efth']

    # Select time if present
    if 'time' in efth.dims:
        efth = efth.isel(time=time_index)

    # Select by lat/lon if provided
    if lat is not None and lon is not None:
        if 'lat' in efth.dims and 'lon' in efth.dims:
            efth = efth.sel(lat=lat, lon=lon, method='nearest')
        elif 'latitude' in efth.dims and 'longitude' in efth.dims:
            efth = efth.sel(latitude=lat, longitude=lon, method='nearest')
        elif 'lat' in efth.coords and 'lon' in efth.coords:
            idx = ((efth.lat - lat)**2 + (efth.lon - lon)**2).argmin().item()
            efth = efth.isel(station=idx)
            lat = ds.lat.isel(station=idx).values
            lon = ds.lon.isel(station=idx).values
        elif 'latitude' in efth.coords and 'longitude' in efth.coords:
            efth = efth.isel(station=((efth.latitude - lat)**2 + (efth.longitude - lon)**2).argmin().item())
        else:
            raise ValueError("Dataset must contain 'lat' and 'lon' coordinates to select by location.")
        
    if site is not None:
        if 'site' in efth.coords:
            efth = efth.sel(site=site)
        else:
            raise ValueError("Dataset must contain 'site' number to select by location.")
    
    # After selection, check dimensions
    if set(efth.dims) != set(['freq', 'dir']):
        raise ValueError(f"Expected dimensions ('freq', 'dir'), got {efth.dims}")

    # Ensure correct order of dims
    efth = efth.transpose('freq', 'dir')

    # Get coordinate values
    freq = efth['freq'].values
    dir_deg = efth['dir'].values

    # Compute bin edges
    freq_edges = _compute_bin_edges(freq)
    dir_edges = _compute_bin_edges(dir_deg)

    # Convert directions to radians
    theta_edges = np.deg2rad(dir_edges)

    # Create meshgrid with edges
    theta_grid, r_grid = np.meshgrid(theta_edges, freq_edges)

    # Plot
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=figsize)
    pcm = ax.pcolormesh(theta_grid, r_grid, efth.values, shading='auto', cmap='RdPu', vmin=vmin, vmax=vmax)

    if style == 'nautical':
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(0)
    elif style == 'oceanographic':
        ax.set_theta_zero_location("N")
        ax.set_rlabel_position(0)
    else:
        ax.set_rlabel_position(90)
    
    # Make radial (r) tick labels smaller
    for label in ax.get_yaxis().get_ticklabels():
        label.set_fontsize(8)
    
    # Add arrow
    if plotVec is not None:
        
        ax.annotate(
            "", 
            xy=(plotVec, rad_lims[1]),    # head position (angle in radians, radius)
            xytext=(0, 0),        # tail position (center)
            arrowprops=dict(arrowstyle="->", color="black", lw=2)
        )
    
    # Radial axis limits
    ax.set_ylim(rad_lims)
    if lat is not None and lon is not None:
        ax.set_title(f"efth Polar Plot (frequency) \nlat={lat:.3f}, lon={lon:.3f}", va='bottom')
    elif site is not None:
        ax.set_title(f"efth Polar Plot (frequency) \nsite={site}", va='bottom')
    plt.colorbar(pcm, ax=ax, label='efth')
    plt.show()
    
    
    
def plot_polar_spec(S, rad, direc, k_l=None, figsize=(8, 6), rad_lims=(0,0.8), vmin=-5, vmax=1, style=None, title=None, savepath=None):
    """
    Creates a polar plot from an np array,
    using dict 'wn' with the corresponding wavenumber and directional grid.

    Parameters:
    - S (np array): any dirctional spectrum.
    - rad (np array): array of wavenumber or frequency
    - direc (np array): array of direction (radians)
    - style (string): 'nautical', 'oceanographic' or other (standard trigonometric by default). 
    
    """


    # Compute bin edges
    k_edges = _compute_bin_edges(rad)
    theta_edges = _compute_bin_edges(direc)

    # Create meshgrid with edges
    theta_grid, r_grid = np.meshgrid(theta_edges, k_edges)

    # Plot
    fig, ax = plt.subplots(subplot_kw={'projection': 'polar'}, figsize=figsize)
    pcm = ax.pcolormesh(theta_grid, r_grid, S.transpose(), shading='auto', cmap='RdPu', vmin=vmin, vmax=vmax)
    
    # Plot spectral cut
    if k_l is not None:
        cir = np.full_like(theta_edges, k_l)
        ax.plot(theta_edges, cir, linestyle=':')

    if style == 'nautical':
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_rlabel_position(0)
    elif style == 'oceanographic':
        ax.set_theta_zero_location("N")
        ax.set_rlabel_position(0)
    else:
        ax.set_rlabel_position(90)
    
    # Make radial (r) tick labels smaller
    for label in ax.get_yaxis().get_ticklabels():
        label.set_fontsize(8)
    
    # Radial axis limits
    ax.set_ylim(rad_lims)
    #ax.set_title("Wind-wave spectrum S", va='bottom')
    plt.colorbar(pcm, ax=ax)
    
    if title is not None:
        ax.set_title(title, va='bottom')
        
    if savepath is not None:
        plt.savefig(savepath, dpi=300, bbox_inches='tight')
        plt.close()
    else:
        plt.show()
    
def _compute_bin_edges(values):
    """Helper to compute bin edges from center values."""
    edges = np.zeros(len(values) + 1)
    edges[1:-1] = (values[:-1] + values[1:]) / 2
    edges[0] = values[0] - (values[1] - values[0]) / 2
    edges[-1] = values[-1] + (values[-1] - values[-2]) / 2
    return edges

def plot_wavenumber_spectra(S, k, phi, u10=None, k_p=None):
    # Plot 1D wavenumber spectra
    # k should be logarithmically spaced for this to work
    
    import matplotlib.pyplot as plt
    from stereoid.oceans.waves.wave_spectra import tuning_param_wb
    from stereoid.oceans.forward_models.RIM_constants import constants as co
    
    Sk = np.trapz(S*k, phi, axis=0)
    omega = np.sqrt(k * 9.81)
    dk = np.gradient(k)
    
    # Find 'spikes' in distribution
    # idx = np.argmax(Sk)
    # print('max Sk: ', Sk[idx])
    # print('Sk at max-1: ', Sk[idx-1])
    # print('Sk at max+1: ', Sk[idx+1])
    
    # Note 1m and 10m wavenumbers
    k1  = 2*np.pi
    k10 = 2*np.pi/10
    
    if u10 is not None:
        # Wave breaking
        k_inv = 1 / k
        k_inv[0] = 0
        C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
        C[0] = 0  # phase velocity
        u_star = u10 * np.sqrt((0.8 + 0.065 * u10) * 1e-3)
        B = k**4 * Sk
        alpha, n, C_b = tuning_param_wb(u_star, C, k)  # Yurovskaya et al. (2013)
        Lambda = k_inv / 2 * (B / alpha) ** (n + 1)
    
    # Wave spectrum
    plt.figure()
    plt.plot(k, Sk)
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
        plt.axvline(x=10*k_p, color='red', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('S (m^2/wavenumber)')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Wave spectrum')
    
    # Slope spectrum
    plt.figure()
    plt.plot(k, k**2 * Sk)
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('k^2*S')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Slope spectrum')
    
    plt.figure()
    plt.plot(k, np.cumsum(k**2 * Sk * dk))
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('rad')
    plt.grid()
    plt.xscale('log')
    plt.title('Slope variance')
    
    # wk-spectrum
    plt.figure()
    plt.plot(k, omega * k * Sk)
    plt.xlabel('k')
    plt.ylabel('omega*k*S')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Slope-velocity cross-spectrum')
    
    plt.figure()
    plt.plot(k, np.cumsum(omega * k * Sk * dk))
    plt.xlabel('k')
    plt.ylabel('m/s')
    plt.grid()
    plt.xscale('log')
    plt.title('Slope-velocity covariance')
    
    # Velocity spectrum
    plt.figure()
    plt.plot(k, omega**2 * Sk)
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('omega^2*S')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Velocity spectrum')
    
    plt.figure()
    plt.plot(k, np.cumsum(omega**2 * Sk * dk))
    plt.xlabel('k')
    plt.ylabel('')
    plt.title('Vertical velocity variance')
    plt.xscale('log')
    plt.grid()
    
    # Curvature spectrum
    plt.figure()
    plt.plot(k, k**4 * Sk)
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('k^4*S')
    plt.title('Curvature spectrum')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    
    if u10 is not None:
        plt.figure()
        plt.plot(k, co.c_q*Lambda)
        plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
        plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
        plt.xlabel('k')
        plt.ylabel('k^3*S')
        plt.title('Lambda')
        plt.grid()
        plt.xscale('log')
        plt.xlim((0.1,11))
        plt.ylim((0,1))
        plt.title('Wave-breaking distribution')
        
def plot_wave_breaking(S, k, phi, u_10):
    
    from stereoid.oceans.forward_models.RIM_constants import constants as co
    from stereoid.oceans.waves.wave_spectra import tuning_param_wb
    
    # gradients and grids
    dk = np.gradient(k)
    dphi = (phi[1] - phi[0]) * np.ones(len(phi))
    k, phi = np.meshgrid(k, phi)
    dk, dphi = np.meshgrid(dk, dphi)

    # wind stress
    u_star = u_10 * np.sqrt((0.8 + 0.065 * u_10) * 1e-3)
    
    # angular frequency and some conversions
    k_inv = 1 / k
    k_inv[0, 0] = 0
    C = np.sqrt(co.g / k + co.gamma * k / co.rho_w)
    C[0, 0] = 0  # phase velocity
    
    # Curvature spectrum
    # we have to be careful, single sided B might be required
    B = k ** 4 * S  # saturation spectrum
    B[0, 0] = 0
    
    # determine k_p
    I_kp = np.argmax(np.sum(S, axis=0))
    k_p = k[0,I_kp]
    k_l = 10*k_p
    
    k_r = np.pi * 2 * 5.405E9 / co.c
    k_d = co.d * k_r
    k_wb = 2 * np.pi / 0.3  # Kudry et al. 2005, above eq. 19
    k_wb_r = np.min((co.b_r * k_r, k_wb))
    
    #### wave breaking
    # distribution of wave breakers
    # k_p = spec_peak( u_10, F )  # spectral peak
    alpha, n, C_b = tuning_param_wb(u_star, C, k)  # Yurovskaya et al. (2013)
    Lambda = k_inv / 2 * (B / alpha) ** (n + 1)

    # fraction of wave breakers
    # FIXME: check this, maybe the lowest k should be related to k_p (Lambda is only valid in the equilibrium range)
    I_lims = np.logical_and(k > 0, k < k_wb_r)
    # I_lims = np.logical_and(k > k_l, k < k_wb_r)
    
    Lambda_int = np.sum(Lambda[I_lims] * dphi[I_lims] * dk[I_lims])
    q = co.c_q * Lambda_int  # eq. 27 in Kudry et al. (2005) and eq. 56 in Kudry et al. (2003)
    
    plt.figure()
    plt.semilogx(k[0,:],co.c_q*np.cumsum(np.sum(Lambda,axis=0)*dphi[0,0]*dk[0,:]))
    plt.axvline(x=4*k_p, color='red', linestyle='--', linewidth=2)
    plt.axvline(x=10*k_p, color='red', linestyle='--', linewidth=2)
    plt.axvline(x=k_wb_r, color='black', linestyle='--', linewidth=2)
    plt.ylabel('$c_q * \ int \Lambda dk$')  # type: ignore
    plt.ylim((0,0.1))
    plt.grid()
    plt.title(f'Wave breaking q = {q:.3f}, U10 = {u_10:2.1f}')
    
    
def plot_merged_spec(B,B_lw,B_sw,k,phi,f=None):
    
    B_lw_int = np.trapz(B_lw.T,phi)
    B_sw_int = np.trapz(B_sw.T,phi)
    B_int = np.trapz(B.T,phi)
    
    I_kp = np.argmax(B_lw_int/k**4)
    k_p = k[I_kp]
    
    fig, ax1 = plt.subplots()
    l1=ax1.semilogx(k,B_int, label='merged spec')
    l2=ax1.semilogx(k,B_lw_int,'--', label='lw spec')
    l3=ax1.semilogx(k,B_sw_int,'--', label='sw spec')
    l4=ax1.axvline(x=k_p, color='black', linestyle='--', linewidth=2, label='k_p')
    l5=ax1.axvline(x=10*k_p, color='black', linestyle='--', linewidth=2, label='k_l')
    ax1.set_ylabel('S*k^4')
    ax1.legend()
    
    if f is not None:
        ax2 = ax1.twinx()
        ax2.semilogx(k,f[0,:],':',color='red')
        ax2.set_ylabel('Transition function')
        
    ax1.grid()    
    plt.show()