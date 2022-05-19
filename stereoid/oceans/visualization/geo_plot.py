import os
import matplotlib.pyplot as plt

from cartopy import config
import cartopy
import cartopy.crs as ccrs
import drama.utils as drutl
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy.ma as ma
import numpy as np
from cartopy.io.shapereader import Reader
from cartopy.feature import ShapelyFeature
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
import matplotlib.ticker as mticker

def guess_cmap(vmin, vmax):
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

def geoplot(xrdata, varname, basedata=None, bvarname='SST', sat='S1', figsize=(3.25, 10),
            vmin=None, vmax=None, bmin=None, bmax=None, bcmap=None, alpha=1,
            cmap=None,  pproj=ccrs.Mercator(), #pproj=ccrs.UTM(31),
            txt=None, lon_min=None, draw_labels=True, db=True,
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

    d = xrdata[varname].values[2:-2]
    if len(d.shape) > 2:
        #print("Selecting %s", sat)
        d = xrdata[varname].sel(sat=sat).values[2:-2]
    if (varname in ["NRCS"]) and db:
        d = 10*np.log10(d)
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
    img_extent = [xrdata.lon.values[2:-2].min(), xrdata.lon.values[2:-2].max(), xrdata.lat.values[2:-2].min(), xrdata.lat.values[2:-2].max()]
    #print(img_extent)
    if lon_min is not None:
        img_extent[0] = lon_min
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
        bim = ax.pcolormesh(basedata.lon.values, basedata.lat.values, based,
                            transform=ccrs.PlateCarree(), zorder=3,
                            vmin=bmin, vmax=bmax)
        bim.set_cmap(bcmap)


    im = ax.pcolormesh(xrdata.lon.values[2:-2], xrdata.lat.values[2:-2], d,
                       transform=ccrs.PlateCarree(), zorder=4,
                       vmin=vmin, vmax=vmax,alpha=alpha) #, transform=rotated_pole)
    im.set_cmap(cmap)
    #ax.add_feature(rivers_10m, zorder=5)
    #ax.coastlines(resolution='10m', zorder=4)

    cbaxes = inset_axes(ax, width="7%", height="20%", loc=4)
    cb = fig.colorbar(im, cax=cbaxes, ticks=[vmin, vmax], orientation='vertical')
    cbaxes.yaxis.tick_left()
    # A text box for the title

    # place a text box in upper left in axes coords
    if txt is not None:
        props = dict(boxstyle='round', facecolor='white', alpha=0.75)
        ax.text(0.05, 0.98, txt, transform=ax.transAxes, fontsize=14,
                verticalalignment='top', bbox=props, zorder=6)

#%%
if __name__ == '__main__':

    import xarray as xr

    import stereoid.sar_performance as strsarperf
    import stereoid.utils.config as st_config
    from stereoid.oceans.read_scenario_California import read_scenario_California

    paths = st_config.parse(section="Paths")
    # Unpack the paths read from user.cfg. If user.cfg is not found user_defaults.cfg is used.
    main_dir = paths["main"]
    datadir = paths["data"]
    pardir = paths["par"]
    resultsdir = paths["results"]
    scn_file = 'California/ocean_lionel.mat'
    fwddir = os.path.join(datadir, "ScatteringModels/Oceans")
    scndir = os.path.join(datadir, "Ocean/Scenarios")
    b_ati = 10
    plotdir = os.path.join(os.path.join(resultsdir, "OceanE2E"), "California")
    plotdir = os.path.join(plotdir, "%4.1f" % b_ati)

#%%
    xrL1 = xr.open_dataset(os.path.join(plotdir,"L1data.nc"))
    xrL2 = xr.open_dataset(os.path.join(plotdir,"L2data.nc"))
#%%
    cali_data, dx = read_scenario_California(os.path.join(scndir, scn_file), smp_out=1e3)
    xrInput = xr.Dataset({"U10s":(("az", "gr"), np.linalg.norm(cali_data["wnd"], axis=-1)),
                          "SST":(("az","gr"), cali_data["sst"]),
                          "lat":(("az","gr"), cali_data["lat"]),
                          "lon":(("az","gr"), cali_data["lon"])})#,
                  #coords={"gr":obsgeo_a.gr[0], "az":az, "sat": ["S1","HA","HB"]})
#%%
    xrL1.lat.values.min()
    xrL1["NRCS"].sel(sat="S1")
    geoplot(xrInput, "SST", sat='HA', cmap='inferno',bvarname="U10s",vmin=8, vmax=15)
#%%
    geoplot(xrL1, "NRCS", sat='HA', vmin=-20, vmax=-8, cmap='viridis',
            basedata=xrInput, bcmap='inferno', bvarname='SST', alpha=0.5,bmin=8, bmax=15)
#%%
    geoplot(xrL1, "GDC", sat='HA', vmin=-30, vmax=30,cmap='RdBu',
            basedata=xrInput, bcmap='inferno', bvarname='SST', alpha=1,bmin=8, bmax=15)
#%%
    xrL1.close()
    xrL2.close()
    #%%
    plt.figure()
    plt.imshow(xrL1["NRCS"].sel(sat="S1"),  origin='lower')
    plt.colorbar()
