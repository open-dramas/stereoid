import os
import matplotlib.pyplot as plt
import matplotlib
import cartopy
import cartopy.crs as ccrs
import drama.utils as drutl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from scipy.signal import convolve2d
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import warnings
warnings.filterwarnings("ignore", message="invalid value encountered in create_collection",category=RuntimeWarning, module="shapely")


land_10m = cartopy.feature.NaturalEarthFeature('physical', 'land', '10m', edgecolor='face', facecolor=cartopy.feature.COLORS['land'])
sea_10m = cartopy.feature.NaturalEarthFeature('physical', 'ocean', '10m', edgecolor='face', facecolor=cartopy.feature.COLORS['water'])

def guess_cmap(vmin, vmax):
    """Choose a colour map from the data range.

    Parameters
    ----------
    vmin, vmax : float
        Colour limits.

    Returns
    -------
    str
        ``'bone'`` for all-negative data (e.g. NRCS in dB), ``'inferno'`` for
        non-negative data, ``'RdBu'`` for a symmetric range below one, and
        ``'hsv'`` otherwise.
    """
    if vmax < 0:
        cmap = 'bone'
    elif vmin >= 0:
        # Coherence
        cmap = 'inferno'
    elif (vmin == (-vmax)) and (vmax < 1):
        cmap = 'RdBu'
    else:
        cmap = 'hsv'
    return cmap


def txt2txt(txt):
    """Convert annotation text to a single string.

    Parameters
    ----------
    txt : str, list or tuple of str, or None
        Annotation text.

    Returns
    -------
    str or None
        Lines joined with newlines, ``txt`` itself if it is a string, or None.
    """
    if type(txt) in (list, tuple):
        #out = ""
        #for t in txt:
        #    out = out + ("%s\n" % t)
        out = "\n".join(txt)
        return out
    elif type(txt) is str:
        return txt
    else:
        return None


def rot_vect(vecd, northing_rad=-np.radians(100)):
    """Rotate 2-D vector components by the track heading for map display.

    Parameters
    ----------
    vecd : numpy.ndarray
        Vectors with components on the last axis, shape ``(n, m, 2)``.
    northing_rad : float, default=-np.radians(100)
        Track heading in radians.

    Returns
    -------
    numpy.ndarray
        Rotated vectors, same shape as ``vecd``.
    """
    rot = northing_rad + np.pi/2
    rot_m = np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]])
    return np.einsum("km,nom->nok", rot_m, vecd)


def geoplot_old(xrdata, varname, basedata=None, bvarname=None, sat=None, pol=None, figsize=(3.25, 10),
            vmin=None, vmax=None, bmin=None, bmax=None, bcmap=None, alpha=1,
            cmap=None,  pproj=ccrs.Mercator(), #pproj=ccrs.UTM(31),
            txt=None, draw_labels=True, db=False, cblabelcolor=None, cblabeltxt='',
            lon_range=None, lat_range=None, ascending=True,
            xlabels_top=False, xlabels_bottom=True, ylabels_left=False, ylabels_right=True):
    """

    :param d:
    :param geo:
    :param figsize: ...
    :param vmin: minimum value shown
    :param vmax: idem
    :param cmap: colormap, if None it chooses soemthing
    :param pproj: map projection used
    :return:
    """
    xrdata = xrdata[varname]
    
    # Change pol names
    if sat == 'S1' and pol == 'V':
        pol = 'M'

    if sat is not None:
        xrdata = xrdata.sel(sat=sat)
    
    if pol is not None:
        xrdata = xrdata.sel(pol=pol)
        
    d = xrdata.values[2:-2]
    
    if db == True:
        d = 10*np.log10(d)

    if vmin is None:
        vmin = np.nanmin(d)
    if vmax is None:
        vmax = np.nanmax(d)
    if cmap is None:
        # guess colormap
        cmap = guess_cmap(vmin, vmax)
    txt = txt2txt(txt)
    
    fig = plt.figure(figsize=figsize, dpi=100)
    ax = plt.axes(projection=pproj)
    fig.subplots_adjust(
        left=0.12,   # IMPORTANT (fixes left labels)
        right=0.92,
        bottom=0.08, # IMPORTANT (fixes bottom labels)
        top=0.98
    )

    try:
        lat = xrdata.latitude.values[2:-2]
        lon = xrdata.longitude.values[2:-2]
    except(AttributeError):
        lat = xrdata.lat.values[2:-2]
        lon = xrdata.lon.values[2:-2]
    
    img_extent = [lon.min(), lon.max(), lat.min(), lat.max()]

    if lon_range is not None:
        img_extent[0] = lon_range[0]
        img_extent[1] = lon_range[1]
    if lat_range is not None:
        img_extent[2] = lat_range[0]
        img_extent[3] = lat_range[1]
    ax = plt.axes(projection=pproj)
    ax.set_extent(img_extent, ccrs.PlateCarree())

    gl = ax.gridlines(crs=ccrs.PlateCarree(), color='gray', draw_labels=draw_labels)
    if draw_labels:
        gl.top_labels = xlabels_top
        gl.left_labels = ylabels_left
        gl.bottom_labels = xlabels_bottom
        gl.right_labels = ylabels_right
        gl.xlines = True
        gl.ylines = True
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {'size': 12}
        gl.ylabel_style = {'size': 12}
        gl.xpadding = 6
        gl.ypadding = 6
        gl.x_inline = False
        gl.y_inline = False
    land_10m = cartopy.feature.NaturalEarthFeature('physical', 'land', '10m', edgecolor='face',facecolor=cartopy.feature.COLORS['land'])
    sea_10m = cartopy.feature.NaturalEarthFeature('physical', 'ocean', '10m', edgecolor='face',facecolor=cartopy.feature.COLORS['water'])
    rivers_10m = cartopy.feature.NaturalEarthFeature('physical', 'rivers_lake_centerlines', '50m',edgecolor='blue',facecolor='none')
    
    ax.add_feature(sea_10m, zorder=1)
    ax.add_feature(land_10m, zorder=2)  # land is specified to plot above ...
    #ax.add_feature(rius_feature, zorder=10)
    
    if not basedata is None:
        based = basedata[bvarname]
        if bmin is None:
            bmin = np.nanmin(based)
        if bmax is None:
            bmax = np.nanmax(based)
        if bcmap is None:
            # guess colormap
            bcmap = guess_cmap(bmin, bmax)
        bim = ax.pcolormesh(basedata.longitude.values, basedata.latitude.values, based,
                            transform=ccrs.PlateCarree(), zorder=3,
                            vmin=bmin, vmax=bmax, shading='nearest')
        bim.set_cmap(bcmap)

    im = ax.pcolormesh(
        lon, lat, d,
        transform=ccrs.PlateCarree(),
        zorder=4,
        vmin=vmin, vmax=vmax,
        alpha=alpha,
        shading='auto'
    )

    im.set_cmap(cmap)
    #ax.add_feature(rivers_10m, zorder=5)
    #ax.coastlines(resolution='10m', zorder=4)
    if ascending:
        

        cbaxes = inset_axes(
            ax,
            width="4.5%",     # smaller = less layout collision
            height="28%",     # slightly taller = avoids clipping ticks
            loc='upper right',
            borderpad=1.2      # CRITICAL: gives breathing room
        )
        # cbaxes = inset_axes(ax, width="7%", height="20%", loc='upper right')
    else:
        cbaxes = inset_axes(
            ax,
            width="4.5%",     # smaller = less layout collision
            height="28%",     # slightly taller = avoids clipping ticks
            loc='lower right',
            borderpad=1.2      # CRITICAL: gives breathing room
        )
        # cbaxes = inset_axes(ax, width="7%", height="20%", loc='lower right')

    cb = fig.colorbar(im, cax=cbaxes, ticks=[vmin, vmax], orientation='vertical')
    #cb.set_label(cblabeltxt, rotation=0)
    
    cbaxes.yaxis.tick_left()
    if not cblabelcolor is None:
        cb.ax.set_xlabel(cblabeltxt, color=cblabelcolor)
        cbaxes.tick_params(labelcolor=cblabelcolor)
    # A text box for the title

    # place a text box in upper left in axes coords
    if ascending:
        if txt is not None:
            props = dict(boxstyle='round', facecolor='white', alpha=0.75)
            ax.text(0.05, 0.02, txt, transform=ax.transAxes, fontsize=14,
                    verticalalignment='bottom', bbox=props, zorder=6)
    else:
        if txt is not None:
            props = dict(boxstyle='round', facecolor='white', alpha=0.75)
            ax.text(0.05, 0.98, txt, transform=ax.transAxes, fontsize=14,
                    verticalalignment='top', bbox=props, zorder=6)

    return fig

def geoplot(
    xrdata, varname,
    basedata=None, bvarname=None,
    sat=None, pol=None,
    figsize=(3.25, 10),
    vmin=None, vmax=None,
    bmin=None, bmax=None,
    bcmap=None,
    alpha=1,
    cmap=None,
    pproj=ccrs.Mercator(),
    txt=None,
    draw_labels=True,
    db=False,
    cblabelcolor=None,
    cblabeltxt='',
    lon_range=None,
    lat_range=None,
    ascending=True,
    xlabels_top=False,
    xlabels_bottom=True,
    ylabels_left=False,
    ylabels_right=True
):
    """Plot one variable of a swath dataset on a map.

    Parameters
    ----------
    xrdata : xarray.Dataset
        Dataset with ``latitude``/``longitude`` (or ``lat``/``lon``) coordinates.
    varname : str
        Variable to plot.
    basedata : xarray.Dataset, optional
        Dataset drawn underneath, for example SST.
    bvarname : str, optional
        Variable of ``basedata`` to draw.
    sat, pol : str, optional
        Satellite and polarization to select. ``'V'`` and ``'H'`` are mapped to
        ``'M'`` and ``'m'`` for Sentinel-1.
    figsize : tuple, default=(3.25, 10)
        Figure size in inches.
    vmin, vmax : float, optional
        Colour limits; default to the data range.
    bmin, bmax : float, optional
        Colour limits of the base layer.
    bcmap, cmap : str, optional
        Colour maps; chosen with ``guess_cmap`` when not given.
    alpha : float, default=1
        Opacity of the data layer.
    pproj : cartopy.crs.Projection, default=Mercator
        Map projection.
    txt : str or list of str, optional
        Annotation text.
    draw_labels : bool, default=True
        Draw gridline labels.
    db : bool, default=False
        Plot ``10*log10`` of the data.
    cblabelcolor : str, optional
        Colour of the colour-bar label.
    cblabeltxt : str, default=''
        Colour-bar label.
    lon_range, lat_range : tuple of float, optional
        Map extent; defaults to the data extent.
    ascending : bool, default=True
        Whether the pass is ascending.
    xlabels_top, xlabels_bottom, ylabels_left, ylabels_right : bool
        Which gridline labels to draw.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with land, ocean and data layers.
    """

    # -------------------------
    # Data selection
    # -------------------------
    xrdata = xrdata[varname]

    if sat == 'S1' and pol == 'V':
        pol = 'M'
    if sat == 'S1' and pol == 'H':
        pol = 'm'

    if sat is not None:
        xrdata = xrdata.sel(sat=sat)
    if pol is not None:
        xrdata = xrdata.sel(pol=pol)

    d = xrdata.values[2:-2]

    if db:
        d = 10 * np.log10(d)

    if vmin is None:
        vmin = np.nanmin(d)
    if vmax is None:
        vmax = np.nanmax(d)

    if cmap is None:
        cmap = guess_cmap(vmin, vmax)

    txt = txt2txt(txt)

    # -------------------------
    # FIGURE + AXES (CRITICAL FIX)
    # -------------------------
    fig = plt.figure(figsize=figsize, dpi=100)
    fig.patch.set_facecolor("white")

    # Manual axes box avoids BOTH clipping and shrink issues
    ax = fig.add_axes([0.14, 0.08, 0.78, 0.88], projection=pproj)
    ax.set_facecolor("white")

    # -------------------------
    # Data coordinates
    # -------------------------
    try:
        lat = xrdata.latitude.values[2:-2]
        lon = xrdata.longitude.values[2:-2]
    except AttributeError:
        lat = xrdata.lat.values[2:-2]
        lon = xrdata.lon.values[2:-2]

    img_extent = [lon.min(), lon.max(), lat.min(), lat.max()]

    if lon_range is not None:
        img_extent[0], img_extent[1] = lon_range
    if lat_range is not None:
        img_extent[2], img_extent[3] = lat_range

    ax.set_extent(img_extent, crs=ccrs.PlateCarree())

    # -------------------------
    # Gridlines (Cartopy-safe)
    # -------------------------
    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=draw_labels,
        linewidth=0.5,
        color='gray'
    )

    gl.top_labels = xlabels_top
    gl.bottom_labels = xlabels_bottom
    gl.left_labels = ylabels_left
    gl.right_labels = ylabels_right

    gl.xlabel_style = {'size': 12}
    gl.ylabel_style = {'size': 12}

    # NOTE: no padding hacks (Cartopy 0.25 instability)

    # -------------------------
    # Base map
    # -------------------------
    land = cartopy.feature.NaturalEarthFeature(
        'physical', 'land', '10m',
        facecolor=cartopy.feature.COLORS['land']
    )

    ocean = cartopy.feature.NaturalEarthFeature(
        'physical', 'ocean', '10m',
        facecolor=cartopy.feature.COLORS['water']
    )

    ax.add_feature(ocean, zorder=1)
    ax.add_feature(land, zorder=2)

    # -------------------------
    # Optional base layer
    # -------------------------
    if basedata is not None:
        based = basedata[bvarname]

        if bmin is None:
            bmin = np.nanmin(based)
        if bmax is None:
            bmax = np.nanmax(based)

        if bcmap is None:
            bcmap = guess_cmap(bmin, bmax)

        bim = ax.pcolormesh(
            basedata.longitude.values,
            basedata.latitude.values,
            based,
            transform=ccrs.PlateCarree(),
            shading='auto',
            vmin=bmin,
            vmax=bmax,
            zorder=3
        )
        bim.set_cmap(bcmap)

    # -------------------------
    # Main data
    # -------------------------
    im = ax.pcolormesh(
        lon, lat, d,
        transform=ccrs.PlateCarree(),
        shading='auto',
        vmin=vmin, vmax=vmax,
        alpha=alpha,
        zorder=4
    )
    im.set_cmap(cmap)

    # -------------------------
    # Inset colorbar (UNCHANGED, stable)
    # -------------------------

    if ascending:
        cbaxes = inset_axes(ax, width="7%", height="20%", loc='upper right')
    else:
        cbaxes = inset_axes(ax, width="7%", height="20%", loc='lower right')

    cb = fig.colorbar(im, cax=cbaxes, ticks=[vmin, vmax])
    cbaxes.yaxis.set_ticks_position('left')

    if cblabelcolor is not None:
        cb.ax.tick_params(labelcolor=cblabelcolor)

    # -------------------------
    # Text annotation
    # -------------------------
    if txt is not None:
        props = dict(boxstyle='round', facecolor='white', alpha=0.75)

        ax.text(
            0.05, 0.05 if ascending else 0.95,
            txt,
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment='bottom' if ascending else 'top',
            bbox=props,
            zorder=6
        )

    return fig

def conv2(x, y, mode='same'):
    return np.rot90(convolve2d(np.rot90(x, 2), np.rot90(y, 2), mode=mode), 2)

def geoquiver(xrdata, field, decim=10, basedata=None, bvarname='SST', sat='S1', figsize=(3.25, 6),
              vmin=None, vmax=None, bmin=None, bmax=None, bcmap=None, alpha=1, scale=None,widths=1,
              cmap=None,  pproj=ccrs.Mercator(), #pproj=ccrs.UTM(31),
              txt=None, draw_labels=True, db=True, ascending=True, cblabeltxt='',
              lon_range=None, lat_range=None, base_is_same=False, cblabelcolor=None,
              xlabels_top=False, xlabels_bottom=True, ylabels_left=False, ylabels_right=True):
    """

    :param d:
    :param geo:
    :param figsize: ...
    :param vmin: minimum value shown
    :param vmax: idem
    :param cmap: colormap, if None it chooses soemthing
    :param pproj: map projection used
    :return:
    """
    
    if 'lat' in xrdata and 'latitude' not in xrdata:
        xrdata = xrdata.rename({"lat": "latitude"})
        xrdata = xrdata.rename({"lon": "longitude"})
    
    if basedata is not None:    
        if 'lat' in basedata and 'latitude' not in basedata:
            basedata = basedata.rename({"lat": "latitude"})
            basedata = basedata.rename({"lon": "longitude"})
    
    # FIXME: override this function, it is not clear why it gives NaN's
    d = np.zeros_like(field)
    mask = np.linalg.norm(field, axis=-1) > 0
    field[:, :, 0] = np.where(mask > 0, field[:, :, 0], 0)
    field[:, :, 1] = np.where(mask > 0, field[:, :, 1], 0)
    fmask = drutl.smooth(mask, decim)
    # divide only where valid, so empty windows (fmask == 0) don't give 0/0
    for i in range(2):
        d[:, :, i] = np.divide(drutl.smooth(field[:, :, i], decim), fmask,
                               out=np.zeros(fmask.shape), where=mask & (fmask > 0))
    #dfilt=np.ones((decim,decim))/decim**2
    #d[:, :, 0]=  conv2(field[:,:,0], dfilt)
    #d[:, :, 1] = conv2(field[:,:,1], dfilt)
    d = d[2:-2:decim,::decim, :]

    #d = ma.masked_invalid(d)
    if vmin is None:
        vmin = np.nanmin(d)
    if vmax is None:
        vmax = np.nanmax(d)
    if cmap is None:
        # guess colormap
        cmap = guess_cmap(vmin, vmax)
    txt = txt2txt(txt)
    fig = plt.figure(figsize=figsize)
    img_extent = [xrdata.longitude.values[2:-2].min(), xrdata.longitude.values[2:-2].max(), xrdata.latitude.values[2:-2].min(), xrdata.latitude.values[2:-2].max()]
    #print(img_extent)
    if lon_range is not None:
        img_extent[0] = lon_range[0]
        img_extent[1] = lon_range[1]
    if lat_range is not None:
        img_extent[2] = lat_range[0]
        img_extent[3] = lat_range[1]
    ax = plt.axes(projection=pproj)
    # ax = plt.subplot(1, 1, 1, projection=ccrs.EuroPP())
    ax.set_extent(img_extent, ccrs.PlateCarree())
    # ax.stock_img()
    gl = ax.gridlines(crs=ccrs.PlateCarree(), color='gray', draw_labels=draw_labels)
    if draw_labels:
        gl.top_labels = xlabels_top
        gl.left_labels = ylabels_left
        gl.bottom_labels = xlabels_bottom
        gl.right_labels = ylabels_right
        #gl.xlocator = mticker.FixedLocator([2.6, 3.1, 3.6, 4.1])
        #gl.ylocator = mticker.FixedLocator([41.5, 42, 42.5, 43])
        gl.xlines = True
        gl.ylines = True
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {'size': 12}
        gl.ylabel_style = {'size': 12}
    land_10m = cartopy.feature.NaturalEarthFeature('physical', 'land', '10m',
                                                   edgecolor='face',
                                                   facecolor=cartopy.feature.COLORS['land'])
    sea_10m = cartopy.feature.NaturalEarthFeature('physical', 'ocean', '10m',
                                                  edgecolor='face',
                                                  facecolor=cartopy.feature.COLORS['water'])
    rivers_10m = cartopy.feature.NaturalEarthFeature('physical', 'rivers_lake_centerlines', '50m',
                                                     edgecolor='blue',
                                                     facecolor='none')
    ax.add_feature(sea_10m, zorder=1)
    ax.add_feature(land_10m, zorder=2)  # land is specified to plot above ...
    #ax.add_feature(rius_feature, zorder=10)
    if not basedata is None:
        based = basedata[bvarname]
        if bmin is None:
            bmin = np.nanmin(based)
        if bmax is None:
            bmax = np.nanmax(based)
        if bcmap is None:
            # guess colormap
            bcmap = guess_cmap(bmin, bmax)
        bim = ax.pcolormesh(basedata.longitude.values, basedata.latitude.values, based,
                            transform=ccrs.PlateCarree(), zorder=3,
                            vmin=bmin, vmax=bmax)
        bim.set_cmap(bcmap)

    cnorm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    strm_wst = ax.quiver(xrdata.longitude.values[2:-2:decim,::decim],
                         xrdata.latitude.values[2:-2:decim,::decim],
                        #  xrdata.longitude.values[::decim],
                        #  xrdata.latitude.values[2:-2:decim],
                         d[:, :, 0], d[:, :, 1],
                         np.linalg.norm(d, axis=-1),
                         transform=ccrs.PlateCarree(), zorder=4,
                         cmap=cmap, norm=cnorm, scale=scale,linewidths=widths)
    #ax.add_feature(rivers_10m, zorder=5)
    #ax.coastlines(resolution='10m', zorder=4)
    if ascending:
        cbaxes = inset_axes(ax, width="7%", height="20%", loc='upper right')
    else:
        cbaxes = inset_axes(ax, width="7%", height="20%", loc='lower right')
    if base_is_same:
        cb = fig.colorbar(bim, cax=cbaxes, ticks=[bmin, bmax], orientation='vertical')
    else:
        cb = fig.colorbar(strm_wst, cax=cbaxes, ticks=[vmin, vmax], orientation='vertical')
    if not cblabelcolor is None:
        cbaxes.tick_params(labelcolor=cblabelcolor)
    cbaxes.yaxis.tick_left()
    cb.ax.set_xlabel(cblabeltxt, color=cblabelcolor)
    # cb.set_label(cblabeltxt, rotation=0)
    # A text box for the title

    # place a text box in upper left in axes coords
    if ascending:
        if txt is not None:
            props = dict(boxstyle='round', facecolor='white', alpha=0.75)
            ax.text(0.05, 0.05, txt, transform=ax.transAxes, fontsize=14,
                    verticalalignment='bottom', bbox=props, zorder=6)
    else:
        if txt is not None:
            props = dict(boxstyle='round', facecolor='white', alpha=0.75)
            ax.text(0.05, 0.95, txt, transform=ax.transAxes, fontsize=14,
                    verticalalignment='top', bbox=props, zorder=6)

    return fig

def geoquiver_fast(
        xrdata, field, decim=10, basedata=None, bvarname='SST',
        sat='S1', figsize=(3.25, 6),
        vmin=None, vmax=None, bmin=None, bmax=None,
        bcmap=None, alpha=1, scale=None, widths=1,
        cmap=None, pproj=ccrs.Mercator(),
        txt=None, draw_labels=True, db=True,
        ascending=True, cblabeltxt='',
        lon_range=None, lat_range=None,
        base_is_same=False, cblabelcolor=None,
        xlabels_top=False, xlabels_bottom=True,
        ylabels_left=False, ylabels_right=True):

    if 'lat' in xrdata and 'latitude' not in xrdata:
        xrdata = xrdata.rename({'lat': 'latitude',
                                'lon': 'longitude'})

    if basedata is not None:
        if 'lat' in basedata and 'latitude' not in basedata:
            basedata = basedata.rename({'lat': 'latitude',
                                        'lon': 'longitude'})

    # ------------------------------------------------------------------
    # Faster vector smoothing section
    # ------------------------------------------------------------------

    u = field[:, :, 0]
    v = field[:, :, 1]

    mask = (u * u + v * v) > 0

    fmask = drutl.smooth(mask.astype(np.float32), decim)

    sm_u = drutl.smooth(u, decim)
    sm_v = drutl.smooth(v, decim)

    d = np.zeros_like(field)

    valid = mask & (fmask > 0)

    d[:, :, 0][valid] = sm_u[valid] / fmask[valid]
    d[:, :, 1][valid] = sm_v[valid] / fmask[valid]

    d = d[2:-2:decim, ::decim, :]

    mag = np.sqrt(d[:, :, 0]**2 + d[:, :, 1]**2)

    # ------------------------------------------------------------------
    # Color limits
    # ------------------------------------------------------------------

    if vmin is None:
        vmin = np.nanmin(mag)

    if vmax is None:
        vmax = np.nanmax(mag)

    if cmap is None:
        cmap = guess_cmap(vmin, vmax)

    txt = txt2txt(txt)

    # ------------------------------------------------------------------
    # Cache coordinate arrays
    # ------------------------------------------------------------------

    lon = xrdata.longitude.values
    lat = xrdata.latitude.values

    lon_inner = lon[2:-2]
    lat_inner = lat[2:-2]

    fig = plt.figure(figsize=figsize)

    img_extent = [
        lon_inner.min(),
        lon_inner.max(),
        lat_inner.min(),
        lat_inner.max()
    ]

    if lon_range is not None:
        img_extent[0] = lon_range[0]
        img_extent[1] = lon_range[1]

    if lat_range is not None:
        img_extent[2] = lat_range[0]
        img_extent[3] = lat_range[1]

    ax = plt.axes(projection=pproj)
    ax.set_extent(img_extent, ccrs.PlateCarree())

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        color='gray',
        draw_labels=draw_labels
    )

    if draw_labels:
        gl.top_labels = xlabels_top
        gl.left_labels = ylabels_left
        gl.bottom_labels = xlabels_bottom
        gl.right_labels = ylabels_right
        gl.xlines = True
        gl.ylines = True
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        gl.xlabel_style = {'size': 12}
        gl.ylabel_style = {'size': 12}

    ax.add_feature(sea_10m, zorder=1)
    ax.add_feature(land_10m, zorder=2)

    # ------------------------------------------------------------------
    # Background field
    # ------------------------------------------------------------------

    if basedata is not None:

        based = basedata[bvarname]

        if bmin is None:
            bmin = np.nanmin(based)

        if bmax is None:
            bmax = np.nanmax(based)

        if bcmap is None:
            bcmap = guess_cmap(bmin, bmax)

        bim = ax.pcolormesh(
            basedata.longitude.values,
            basedata.latitude.values,
            based,
            transform=ccrs.PlateCarree(),
            zorder=3,
            vmin=bmin,
            vmax=bmax,
        )

        bim.set_cmap(bcmap)

    # ------------------------------------------------------------------
    # Quiver
    # ------------------------------------------------------------------

    lon_dec = lon[2:-2:decim, ::decim]
    lat_dec = lat[2:-2:decim, ::decim]

    cnorm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)

    strm_wst = ax.quiver(
        lon_dec,
        lat_dec,
        d[:, :, 0],
        d[:, :, 1],
        mag,
        transform=ccrs.PlateCarree(),
        zorder=4,
        cmap=cmap,
        norm=cnorm,
        scale=scale,
        linewidths=widths
    )

    if ascending:
        cbaxes = inset_axes(
            ax,
            width="7%",
            height="20%",
            loc='upper right'
        )
    else:
        cbaxes = inset_axes(
            ax,
            width="7%",
            height="20%",
            loc='lower right'
        )

    if base_is_same:
        cb = fig.colorbar(
            bim,
            cax=cbaxes,
            ticks=[bmin, bmax],
            orientation='vertical'
        )
    else:
        cb = fig.colorbar(
            strm_wst,
            cax=cbaxes,
            ticks=[vmin, vmax],
            orientation='vertical'
        )

    if cblabelcolor is not None:
        cbaxes.tick_params(labelcolor=cblabelcolor)

    cbaxes.yaxis.tick_left()
    cb.ax.set_xlabel(cblabeltxt, color=cblabelcolor)

    if txt is not None:

        props = dict(
            boxstyle='round',
            facecolor='white',
            alpha=0.75
        )

        if ascending:
            ax.text(
                0.05, 0.02, txt,
                transform=ax.transAxes,
                fontsize=14,
                verticalalignment='bottom',
                bbox=props,
                zorder=6
            )
        else:
            ax.text(
                0.05, 0.98, txt,
                transform=ax.transAxes,
                fontsize=14,
                verticalalignment='top',
                bbox=props,
                zorder=6
            )

    return fig

def plot_scene(scene,value,vmin=0.0,vmax=15.0):
    
    if value == 'u10s':
        if 'wnd_u' in scene:
            plot_data = np.stack([scene.wnd_u, scene.wnd_v], axis=-1)
        elif 'uwnd' in scene: 
            plot_data = np.stack([scene.uwnd, scene.vwnd], axis=-1)
    elif value == 'u10s_wrf':
        plot_data = np.stack([scene.wnd_u_wrf, scene.wnd_v_wrf], axis=-1)
    elif value == 'tsc':
        if 'tsc_u' in scene:
            plot_data = np.stack([scene.tsc_u, scene.tsc_v], axis=-1)
        elif 'u' in scene:
            plot_data = np.stack([scene.u, scene.v], axis=-1)
    else:
        print('Error: must be either "u10s" or "tsc"')
        return 1
    
    rot_angle = -scene['phi_r']
    
    plot_data = rot_vect(plot_data, northing_rad=-np.radians(90)+np.mean(rot_angle))
    scene[value] = (['az', 'grg'], np.linalg.norm(plot_data, axis=-1))

    if 'lat' in scene:
        lat_range   = [scene.lat.values.min(),  scene.lat.values.max()]
        lon_range   = [scene.lon.values.min(), scene.lon.values.max()]
    else:
        lat_range   = [scene.latitude.values.min(),  scene.latitude.values.max()]
        lon_range   = [scene.longitude.values.min(), scene.longitude.values.max()]

    # Plot
    
    scale = 300
    bcmap='cividis'
    cblabelcolor='black'
    cmap="gray_r"
    
    if value == 'tsc':
        scale = 20
        bcmap = 'plasma'
        cmap="gray"
        
    fig = geoquiver(scene, plot_data, decim=11, basedata=scene, bvarname=value, sat='S1', figsize=(3,6), vmin=0, vmax=0.01, 
              cmap=cmap, bmin=vmin, bmax=vmax, bcmap=bcmap, alpha=0.5, scale=scale, widths=1, txt=f'{value} (m/s)', 
              db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor=cblabelcolor, base_is_same=True)
    
    plt.show()