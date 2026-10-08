"""
Spectral Plotting Module
=====================

This module provides functionality to create plots of wave and SAR spectra.
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import trapezoid
import xarray as xr


def plot_polar_efth(ds, time_index=0, lat=None, lon=None, site=None, plotVec=None, figsize=(8, 6), rad_lims=(0,0.4), vmin=0, vmax=0.2, style=None, db=False):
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
    if db == True:
        pcm = ax.pcolormesh(theta_grid, r_grid, 10*np.log10(efth.values), shading='auto', cmap='RdPu', vmin=vmin, vmax=vmax)
    else:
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
    if db == True:
        plt.colorbar(pcm, ax=ax, label='efth (dB)')
    else:
        plt.colorbar(pcm, ax=ax, label='efth')
    
    return fig
    
    
    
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
    
    Sk = trapezoid(S*k, phi, axis=0)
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
    plot_wave_spectrum(S,k, phi, k_p=k_p)
    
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

def plot_wave_spectrum(S,k, phi, k_p=None):

    # Note 1m and 10m wavenumbers
    k1  = 2*np.pi
    k10 = 2*np.pi/10
    
    # Polar integral: dA = int r dr dphi
    Sk = trapezoid(S*k, phi, axis=0)

    plt.figure()
    plt.plot(k, Sk)
    plt.axvline(x=k1, color='black', linestyle=':', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
        plt.axvline(x=10*k_p, color='red', linestyle=':', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('S (m^2/wavenumber)')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Wave spectrum')
    if k_p is not None:
        plt.legend(('S(k)','1m','10m','k_p','10k_p'))
    else:
        plt.legend(('S(k)','1m','10m'))
        
def plot_curve_spectrum(B, k, phi, k_p=None):

    # Note 1m and 10m wavenumbers
    k1  = 2*np.pi
    k10 = 2*np.pi/10
    
    # Polar integral: dA = int r dr dphi
    Bk = trapezoid(B*k, phi, axis=0)

    plt.figure()
    plt.plot(k, Bk)
    plt.axvline(x=k1, color='black', linestyle=':', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    if k_p is not None:
        plt.axvline(x=k_p, color='red', linestyle='--', linewidth=2)
        plt.axvline(x=10*k_p, color='red', linestyle=':', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('B')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Curvature spectrum')
    if k_p is not None:
        plt.legend(('B(k)','1m','10m','k_p','10k_p'))
    else:
        plt.legend(('B(k)','1m','10m'))

def plot_transfer_function(T, k, phi):

    # Note 1m and 10m wavenumbers
    k1  = 2*np.pi
    k10 = 2*np.pi/10
    
    Tk = np.abs(trapezoid(T*k, phi, axis=0))

    plt.figure()
    plt.plot(k, Tk)
    plt.axvline(x=k1, color='black', linestyle='--', linewidth=2)
    plt.axvline(x=k10, color='black', linestyle='--', linewidth=2)
    plt.xlabel('k')
    plt.ylabel('|T(k)|')
    plt.grid()
    plt.xscale('log')
    plt.yscale('log')
    plt.title('Transfer function')
    plt.legend(('T(k)','1m','10m'))
        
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
    plt.axvline(x=10*k_p, color='red', linestyle='--', linewidth=2)
    plt.axvline(x=k_wb_r, color='black', linestyle='--', linewidth=2)
    plt.ylabel(r'$c_q * \ int \Lambda dk$')
    plt.ylim((0,0.1))
    plt.grid()
    plt.title(f'Wave breaking q = {q:.3f}, U10 = {u_10:2.1f}')
    
    
def plot_merged_spec(B,B_lw,B_sw,k_p,k,phi,f=None):
    
    B_lw_int = trapezoid(B_lw.T, phi)
    B_sw_int = trapezoid(B_sw.T, phi)
    B_int = trapezoid(B.T, phi)
    
    fig, ax1 = plt.subplots()
    l1=ax1.semilogx(k,B_int, label='merged spec')
    l2=ax1.semilogx(k,B_lw_int,'--', label='lw spec')
    l3=ax1.semilogx(k,B_sw_int,'--', label='sw spec')
    l4=ax1.axvline(x=k_p, color='black', linestyle='--', linewidth=2, label='k_p')
    l5=ax1.axvline(x=10*k_p, color='red', linestyle='--', linewidth=2, label='k_l')
    ax1.set_ylabel('S*k^4')
    ax1.set_ylim((0,0.01))
    ax1.legend()
    
    if f is not None:
        ax2 = ax1.twinx()
        ax2.semilogx(k,f[0,:],':',color='red')
        ax2.set_ylabel('Transition function')
        
    ax1.grid()    
    plt.show()
    
def plot_sar_spec(spec_ds,var,az_ind,grg_ind,sat,pol,halved=False,vmin=None,vmax=None,plot_log=False):
    
    if var == 'crspec':
        data = np.abs( spec_ds['crspec_r'].sel(sat=sat,pol=pol).isel(az=az_ind,grg=grg_ind).values +
                  1j * spec_ds['crspec_i'].sel(sat=sat,pol=pol).isel(az=az_ind,grg=grg_ind).values )
    elif var == 'cospec':
        data = np.abs( spec_ds['cospec_r'].sel(sat=sat,pol=pol).isel(az=az_ind,grg=grg_ind).values +
                   1j* spec_ds['cospec_i'].sel(sat=sat,pol=pol).isel(az=az_ind,grg=grg_ind).values )
    else:
        data = spec_ds[var].sel(sat=sat,pol=pol).isel(az=az_ind,grg=grg_ind).values
    
    ky = spec_ds['ky'].values
    if halved:
        kx  = np.append(-np.flip(spec_ds['kx'].values[1:]), spec_ds['kx'].values)
    else:
        kx  = spec_ds['kx'].values
    
    plt.figure(figsize=(8,6))
    if plot_log == True:
        data[np.abs(data<1e-9)] = 1e-9
        plt.pcolormesh(kx, ky, np.log10(data.T), shading="nearest", vmin=vmin, vmax=vmax)
    else:
        plt.pcolormesh(kx, ky, data.T, shading="nearest", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar()
    cbar.ax.tick_params(labelsize=12)
    # plt.title(f'{var} ({sat}, {pol})')
    plt.xlabel('kx (rad/m)',fontsize=14)
    plt.ylabel('ky (rad/m)',fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)