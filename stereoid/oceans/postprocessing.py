import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from datetime import datetime
import os
from html import escape
from reportlab.lib.pagesizes import A4 
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
import io

import stereoid.oceans.forward_models.spectrum_tools as spec_tools
import stereoid.oceans.visualization.geo_plot as gplt
import stereoid.oceans.visualization.wave_spectra_plot as wsplt
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.inversion.retrieval_tools as retrieval_tools
import stereoid.oceans.io.read_tools as read_tools
from drama.io import cfg


def _selected_mission_sections(mission_config, params_fwd):
    """List the mission-config sections actually used by a forward-model run.

    The mission configuration file defines many alternative antenna,
    formation, and mode sections (e.g. several receiver antenna variants and
    both WM/IWS mode timings); only a handful of these are relevant to any
    given run, as chosen by ``params_fwd``. This selects just those sections
    instead of dumping the whole file.
    """
    section_names = []

    def add(name):
        if name and name not in section_names and hasattr(mission_config, name):
            section_names.append(name)

    # Sections that apply regardless of the chosen antenna/mode
    for common_section in ("orbit", "sar", "sync_errors"):
        add(common_section)

    # Transmitter (Sentinel-1) and selected formation baseline
    add("sentinel")
    add("formation_primary")

    # Selected companion receiver antennas
    rx_cpc_name = getattr(params_fwd, "rx_cpc_name", None)
    rx_ipc_name = getattr(params_fwd, "rx_ipc_name", None)
    add(rx_cpc_name)
    add(rx_ipc_name)

    # Antenna element sub-sections referenced by the selected antennas
    for antenna_name in (rx_cpc_name, rx_ipc_name):
        if antenna_name and hasattr(mission_config, antenna_name):
            element_pattern = getattr(
                getattr(mission_config, antenna_name), "element_pattern", None
            )
            if element_pattern is not None:
                for sub_section_name in np.atleast_1d(element_pattern):
                    add(str(sub_section_name))

    # Selected acquisition mode (e.g. WM, IWS)
    add(getattr(params_fwd, "mode", None))

    return section_names


def _mission_config_table(mission_config_file, params_fwd, doc, styles):
    """Build a report table from the mission settings selected by ``params_fwd``.

    Parameters
    ----------
    mission_config_file : str or os.PathLike
        Path to the mission configuration file.
    params_fwd : drama.io.cfg.ConfigFile
        Forward-model configuration used to pick the relevant antenna,
        formation, and mode sections out of the mission configuration.
    doc : reportlab.platypus.SimpleDocTemplate
        Report document providing available table width.
    styles : reportlab.lib.styles.StyleSheet1
        ReportLab styles used to format table cells.

    Returns
    -------
    reportlab.platypus.Table
        Formatted table of configuration sections, parameter names, and values.
    """
    mission_config = cfg.ConfigFile(mission_config_file)
    normal = styles["BodyText"]
    rows = [[
        Paragraph("Section", normal),
        Paragraph("Parameter", normal),
        Paragraph("Value", normal),
    ]]

    for section_name in _selected_mission_sections(mission_config, params_fwd):
        section = getattr(mission_config, section_name)
        for parameter_name in section.elements:
            if parameter_name in {"we_tx_phase_1", "we_tx_phase_2", "we_tx_phase_3"}:
                continue
            value = getattr(section, parameter_name)
            if isinstance(value, np.ndarray):
                value = np.array2string(value, separator=", ")
            rows.append([
                Paragraph(escape(section_name), normal),
                Paragraph(escape(parameter_name), normal),
                Paragraph(escape(str(value)).replace("\n", "<br/>"), normal),
            ])

    table = Table(
        rows,
        colWidths=[0.32 * doc.width, 0.28 * doc.width, 0.40 * doc.width],
        repeatRows=1,
    )
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table

def _magnitude_direction_rmse(true_u, true_v, est_u, est_v):
    """RMSE of the vector magnitude (same units as input) and of the direction (degrees)."""
    true_c = np.asarray(true_u) + 1j*np.asarray(true_v)
    est_c = np.asarray(est_u) + 1j*np.asarray(est_v)
    mag_rmse = np.sqrt(np.nanmean((np.abs(est_c) - np.abs(true_c))**2))
    dir_err = np.angle(est_c*np.conj(true_c), deg=True)  # wrapped to [-180, 180]
    dir_rmse = np.sqrt(np.nanmean(dir_err**2))
    return mag_rmse, dir_rmse

def _side_by_side_tables(left_rows, right_rows):
    """Two compact Parameter/Value tables placed next to each other, centred."""
    compact_style = TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("LEADING", (0, 0), (-1, -1), 9.5),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ])
    tables = [Table([["Parameter", "Value"]] + rows, style=compact_style)
              for rows in (left_rows, right_rows)]
    table = Table([tables], hAlign='CENTER', colWidths=[t.wrap(0, 0)[0] + 12 for t in tables])
    table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    return table

def _density_heatmap(x, y, bins, rmse, ax=None, units='m/s'):
    """Plot y against x as a log-count 2D histogram with a small inset colorbar (bottom-right).

    The given rmse (the report's vector RMSE, so figure and table agree) and the squared
    Pearson correlation r^2 of x and y are printed top-left.
    """
    ax = ax or plt.gca()
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() > 1:
        r2 = np.corrcoef(x[valid], y[valid])[0, 1]**2
        ax.text(0.03, 0.97, f'RMSE = {rmse:.3f} {units}\n$r^2$ = {r2:.3f}', transform=ax.transAxes,
                ha='left', va='top', fontsize=8,
                bbox=dict(boxstyle='round', facecolor='white', edgecolor='0.7', alpha=0.85))
    counts, _, _, hist_img = ax.hist2d(x[valid], y[valid], bins=[bins, bins],
                                       cmap='plasma', norm=LogNorm(), cmin=1)
    if np.isfinite(counts).any():
        hist_img.set_clim(1, 10**np.ceil(np.log10(np.nanmax(counts))))  # round max up to next decade
    cax = ax.inset_axes([0.88, 0.06, 0.025, 0.22])
    cbar = plt.colorbar(hist_img, cax=cax, orientation='vertical')
    cbar.ax.yaxis.set_ticks_position('left')  # keep tick labels inside the plot
    cbar.ax.yaxis.set_label_position('right')
    cbar.set_label('Count', fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.ax.minorticks_off()
    return hist_img

def write_report_inv(params_inv,params_fwd):
    """Create a PDF summary report for a completed inversion run.

    Parameters
    ----------
    params_inv : drama.io.cfg.ConfigFile
        Inversion configuration with run paths and mission settings.
    params_fwd : drama.io.cfg.ConfigFile
        Linked forward configuration describing the input scene and scenario.

    Returns
    -------
    None
        The PDF report is written to the inversion run directory.

    The function gathers available scene, L1, and L2 products with run
    configuration details into a processing report.
    """
    
    print('Generating processing report...')
    
    tnowshort       = datetime.now().strftime("%Y%m%dT%H%M")
    tnowlong        = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
    # Attributes
    dau             = getattr(params_inv,'dau')
    run_name        = getattr(params_inv,'run_name')
    scenario        = getattr(params_fwd,'scenario')
    spec_run        = getattr(params_fwd,'spec_run')
    ascending       = getattr(params_fwd,'ascending',True)
    
    # Paths
    run_dir         = getattr(params_inv,'run_dir')
    output_pdf      = os.path.join(run_dir,f'swb_report_inv_{tnowshort}.pdf')
    pattern         = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'

    # Intermediate
    int_file        = f'intermediate_vars_nonoise_{pattern}.nc'
    int_path        = os.path.join(run_dir,'intermediate',int_file)
    
    # Level 1
    nrcs_file       = f'COV_{pattern}.nc'
    dop_file        = f'GDC_{pattern}.nc'
    imacs_file      = f'MACS_{pattern}.nc'
    cutoff_file     = f'cut_off_{pattern}.nc'
    icsm_file       = f'ICSM_{pattern}.nc'

    # Level 2
    l2_file         = f'L2_{pattern}.nc'
    l2Path          = os.path.join(run_dir,'L2',l2_file)

    # === Set up PDF document ===
    doc         = SimpleDocTemplate(output_pdf, pagesize=A4, leftMargin=1*cm,rightMargin=1*cm,topMargin=1.5*cm,bottomMargin=1*cm)
    styles      = getSampleStyleSheet()
    elements    = []

    # === Header ===
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("Harmony SWB Report", styles["Title"]))
    elements.append(Paragraph(f'Run name: {getattr(params_inv,'run_name')}', styles["BodyText"]))
    elements.append(Paragraph(f'Created on {tnowlong}', styles["BodyText"]))
    # elements.append(Paragraph(f'SWB version: {commit_hash}', styles["BodyText"]))
    elements.append(Spacer(1, 5))


    # === Read data ===
    
    # Input scene
    if os.path.isfile(os.path.join(run_dir,'input_scene','input_scene.nc')):
        modelData           = xr.open_dataset(os.path.join(run_dir,'input_scene','input_scene.nc'))
        modelData['dir0']   = np.arctan2(modelData['wnd_v'], modelData['wnd_u'])
        modelData['norm0']  = np.sqrt(modelData['wnd_v']**2 + modelData['wnd_u']**2)
        rot_angle           = -modelData['phi_r']
        
    else:
        model, _  = scene_tools.read_scene(params_fwd)
        modelData = xr.Dataset(
            data_vars=dict(
                wnd_u       = (["az", "grg"], model['wnd_u']),
                wnd_v       = (["az", "grg"], model['wnd_v']),
                wnd_norm    = (["az", "grg"], model['wnd_norm']),
                wnd_dir     = (["az", "grg"], model['wnd_dir']),
                tsc_u       = (["az", "grg"], model['tsc_u']),
                tsc_v       = (["az", "grg"], model['tsc_v']),
                tsc_dir     = (['az','grg'], np.arctan2(model['tsc_v'], model['tsc_u'])),
            ),
            coords=dict(
                longitude   = (["az", "grg"], model['longitude']),
                latitude    = (["az", "grg"], model['latitude'])
            ),
            attrs=dict(
                dx          = model['dx'],
                dy          = model['dy'],
            )
        )
        if 'wave_breaking' in model.keys():
            modelData = modelData.assign(dict(q = (["az", "grg"], model['wave_breaking'])))
        if 'depth' in model.keys():
            modelData = modelData.assign(dict(depth = (["az", "grg"], model['depth'])))
            
        if getattr(params_fwd,'model_reader') != 'swath':
            model['rot_angle'] = np.radians(model['rot_angle'])
            
        rot_angle = model['rot_angle']

    # === Input scene and Estimated L2 ===
    # The input scene is stored as U10s (read_scene converts U10 inputs with
    # U10s = U10 - TSC) and the L2 wind is always U10s, so compare directly
    wind_label   = 'U10s'

    # Title
    elements.append(Paragraph(f"<b>{wind_label} estimation</b>", styles["Heading2"]))

    # Spatial extent of plots
    lat_range   = [modelData.latitude.values.min(),  modelData.latitude.values.max()]
    lon_range   = [modelData.longitude.values.min(), modelData.longitude.values.max()]
    
    # grg_range   = [modelData.grg.values.min(),  modelData.grg.values.max()]
    # az_range    = [modelData.az.values.min(), modelData.az.values.max()]
    figsize     = (4, 6)

    u10s                = np.stack([modelData.wnd_u, modelData.wnd_v], axis=-1)
    u10s                = gplt.rot_vect(u10s, northing_rad=-np.radians(90)+np.mean(rot_angle))
    modelData["u10s"]   = (['az', 'grg'], np.linalg.norm(u10s, axis=-1))

    wnd_model_fig = gplt.geoquiver(modelData, u10s, decim=11, basedata=modelData, bvarname='u10s', sat='S1', figsize=figsize, 
        vmin=0, vmax=0.01, cmap="gray_r", bmin=0, bmax=15, bcmap='cividis', alpha=0.5, scale=300, widths=1, ascending=ascending,
        txt=f'{wind_label} input scene (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)

    
    l2Data = xr.open_dataset(l2Path)

    # Remove "estimates" where there should be nans
    # Load some L1 data for this. To be used lower down
    nrcs_path   = os.path.join(run_dir,'L1b',nrcs_file)
    nrcsData    = xr.open_dataset(nrcs_path)
    nan_mask    = 0 * nrcsData.nrcs.sel(sat='S1',pol='M').to_numpy() + 1

    l2Data['wnd_u'] = l2Data['wnd_u'] * nan_mask
    l2Data['wnd_v'] = l2Data['wnd_v'] * nan_mask
    l2Data['tsc_u'] = l2Data['tsc_u'] * nan_mask
    l2Data['tsc_u'] = l2Data['tsc_u'] * nan_mask

    # --- Wind ---
    # Determine U10 in polar
    u10s            = np.stack([l2Data.wnd_u, l2Data.wnd_v], axis=-1)
    u10s            = gplt.rot_vect(u10s, northing_rad=-np.radians(90)+np.mean(rot_angle))
    l2Data["u10s"]  = (['az', 'grg'], np.linalg.norm(u10s, axis=-1))

    # Plot
    wnd_l2_fig = gplt.geoquiver(l2Data, u10s, decim=11, basedata=l2Data, bvarname='u10s', sat='S1', figsize=figsize, 
        vmin=0, vmax=0.01, cmap="gray_r", bmin=0, bmax=15, bcmap='cividis', alpha=0.5, scale=300, widths=1, ascending=ascending,
        txt=f'{wind_label} estimate (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)

    # Plot difference map
    wnd_err_u = l2Data.wnd_u - modelData.wnd_u
    wnd_err_v = l2Data.wnd_v - modelData.wnd_v
    u10s_err = np.stack([wnd_err_u, wnd_err_v], axis=-1)
    l2Data["u10s_err"] = (['az', 'grg'], np.linalg.norm(u10s_err, axis=-1))

    wnd_err_fig = gplt.geoplot(l2Data, "u10s_err", cmap='Reds', vmin=0, vmax=5, figsize=figsize, ascending=ascending,
        lat_range=lat_range, lon_range=lon_range, basedata=None,txt=[f"{wind_label} Error (m/s)"])

    
    width = np.round(doc.width*0.32).astype(int)
    wnd_model_i = add_fig_to_pdf(wnd_model_fig, max_width=width)
    wnd_l2_i    = add_fig_to_pdf(wnd_l2_fig, max_width=width)
    wnd_err_i   = add_fig_to_pdf(wnd_err_fig, max_width=width)

    # Create a single row table for wnd images
    data = [[wnd_model_i, wnd_l2_i, wnd_err_i]]
    
    table = Table(data, colWidths=[width, width, width],hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)
    
    wnd_scat = plt.figure(figsize=(5,4))
    wind_rmse = np.sqrt(np.nanmean(np.power(l2Data["u10s_err"],2)))
    _density_heatmap(modelData["u10s"].values, l2Data["u10s"].values,
                     bins=np.linspace(0, 18, 181), rmse=wind_rmse)  # 0.1 m/s bins
    f=plt.plot(np.linspace(0,20,200),np.linspace(0,20,200),'k--', lw=0.8, alpha=0.6)
    plt.grid(alpha=0.3)
    plt.xlabel('True wind speed (m/s)')
    plt.ylabel('Estimated wind speed (m/s)')
    plt.xlim([0,18])
    plt.ylim([0,18])
    wind_ticks = np.arange(0, 19, 2)
    plt.xticks(wind_ticks)
    plt.yticks(wind_ticks)
    plt.gca().set_aspect('equal', adjustable='box')
    scatter_width = 2.8 * width
    wnd_scat_i   = add_fig_to_pdf(wnd_scat, max_width=scatter_width, left=0.15, dpi=300)
    data = [[wnd_scat_i]]
    table = Table(data, colWidths=scatter_width, hAlign='CENTER', spaceBefore=0, spaceAfter=0)
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 10))
    

    # Table
    wind_mean_sim = np.nanmean(modelData["u10s"].values)
    wind_mean_est = np.nanmean(l2Data["u10s"].values)
    wind_mag_rmse, wind_dir_rmse = _magnitude_direction_rmse(
        modelData.wnd_u, modelData.wnd_v, l2Data.wnd_u, l2Data.wnd_v)
    print(f'Mean {wind_label} sim: {wind_mean_sim:.3f} m/s')
    print(f'Mean {wind_label} est: {wind_mean_est:.3f} m/s')
    print(f'{wind_label} RMSE:      {wind_rmse:.3f} m/s')
    print(f'{wind_label} magnitude RMSE: {wind_mag_rmse:.3f} m/s')
    print(f'{wind_label} direction RMSE: {wind_dir_rmse:.2f} deg')

    table = _side_by_side_tables(
        [[f"Mean {wind_label} sim (m/s)", f"{wind_mean_sim:.3f}"],
         [f"Mean {wind_label} est (m/s)", f"{wind_mean_est:.3f}"]],
        [[f"{wind_label} RMSE (m/s)", f"{wind_rmse:.3f}"],
         [f"{wind_label} magnitude RMSE (m/s)", f"{wind_mag_rmse:.3f}"],
         [f"{wind_label} direction RMSE (deg)", f"{wind_dir_rmse:.2f}"]])
    elements.append(Spacer(1, 5))
    elements.append(table)

    # --- TSC ---
    tsc = np.stack([modelData['tsc_u'], modelData['tsc_v']], axis=-1)
    tsc = gplt.rot_vect(tsc, northing_rad=-np.radians(90)+np.mean(rot_angle))
    modelData["tsc_norm"] = (['az', 'grg'], np.linalg.norm(tsc, axis=-1))

    tsc_model_fig = gplt.geoquiver(modelData, tsc, decim=11, basedata=modelData, bvarname='tsc_norm', sat='S1', figsize=figsize, 
        vmin=0, vmax=0.01, cmap="gray", bmin=0, bmax=1.2, bcmap='plasma', alpha=0.5, scale=10, widths=1, ascending=ascending,
        txt='Input scene TSC (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black' , base_is_same=True)

    tsc = np.stack([l2Data['tsc_u'], l2Data['tsc_v']], axis=-1)
    tsc = gplt.rot_vect(tsc, northing_rad=-np.radians(90)+np.mean(rot_angle))
    l2Data["tsc_norm"] = (['az', 'grg'], np.linalg.norm(tsc, axis=-1))

    tsc_l2_fig = gplt.geoquiver(l2Data, tsc, decim=11, basedata=l2Data, bvarname='tsc_norm', sat='S1', figsize=figsize, 
        vmin=0, vmax=0.01, cmap="gray", bmin=0, bmax=1.2, bcmap='plasma', alpha=0.5, scale=10, widths=1, ascending=ascending,
        txt='TSC estimate (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black' , base_is_same=True)

    # Plot difference map
    tsc_err_u           = l2Data.tsc_u - modelData.tsc_u
    tsc_err_v           = l2Data.tsc_v - modelData.tsc_v
    tsc_err             = np.stack([tsc_err_u, tsc_err_v], axis=-1)
    tsc_err             = gplt.rot_vect(tsc_err, northing_rad=-np.radians(90)+np.mean(rot_angle))
    l2Data["tsc_err"]   = (['az', 'grg'], np.linalg.norm(tsc_err, axis=-1))


    tsc_err_fig = gplt.geoplot(l2Data, "tsc_err", cmap='Reds', vmin=0, vmax=1, figsize=figsize, ascending=ascending,
        lat_range=lat_range, lon_range=lon_range, basedata=None,txt=["TSC Error (m/s)"])

    width = np.round(doc.width*0.32).astype(int)
    tsc_model_i = add_fig_to_pdf(tsc_model_fig, max_width=width)
    tsc_l2_i    = add_fig_to_pdf(tsc_l2_fig, max_width=width)
    tsc_err_i   = add_fig_to_pdf(tsc_err_fig, max_width=width)

    # Create a single row table for tsc images
    data = [[tsc_model_i, tsc_l2_i, tsc_err_i]]
    
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    
    # Title
    elements.append(PageBreak())
    elements.append(Paragraph("<b>TSC estimation</b>", styles["Heading2"]))
    elements.append(table)
    
    tsc_scat = plt.figure(figsize=(5,4))
    tsc_rmse = np.sqrt(np.nanmean(np.power(l2Data["tsc_err"],2)))
    _density_heatmap(modelData["tsc_norm"].values, l2Data["tsc_norm"].values,
                     bins=np.linspace(0, 1.5, 151), rmse=tsc_rmse)  # 0.01 m/s bins
    f=plt.plot(np.linspace(0,1.5,150),np.linspace(0,1.5,150),'k--', lw=0.8, alpha=0.6)
    plt.grid(alpha=0.3)
    plt.xlabel('True TSC (m/s)')
    plt.ylabel('Estimated TSC (m/s)')
    plt.xlim([0,1.5])
    plt.ylim([0,1.5])
    tsc_ticks = np.arange(0, 1.51, 0.25)
    plt.xticks(tsc_ticks)
    plt.yticks(tsc_ticks)
    plt.gca().set_aspect('equal', adjustable='box')
   
    scatter_width = 2.8 * width
    tsc_scat_i = add_fig_to_pdf(tsc_scat, max_width=scatter_width, max_height=3*width, left=0.15, dpi=300)
    data = [[tsc_scat_i]]
    table = Table(data, colWidths=scatter_width, hAlign='CENTER', spaceBefore=0, spaceAfter=0)
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)
    elements.append(Spacer(1, 10))

    # Table
    tsc_mean_sim = np.nanmean(modelData["tsc_norm"].values)
    tsc_mean_est = np.nanmean(l2Data["tsc_norm"].values)
    print(f'Mean TSC sim:   {tsc_mean_sim:.3f} m/s')
    print(f'Mean TSC est:   {tsc_mean_est:.3f} m/s')
    print(f'TSC RMSE:       {tsc_rmse:.3f} m/s')

    table = _side_by_side_tables(
        [["Mean TSC sim (m/s)", f"{tsc_mean_sim:.3f}"],
         ["Mean TSC est (m/s)", f"{tsc_mean_est:.3f}"]],
        [["TSC RMSE (m/s)", f"{tsc_rmse:.3f}"]])
    elements.append(Spacer(1, 5))
    elements.append(table)
    
    # === TSC gradients ===   
    vort_true, div_true = retrieval_tools.estimate_tsc_gradients(np.stack((modelData.tsc_u,modelData.tsc_v),axis=-1), modelData['latitude'], params_inv, f_type='gaussian')
    
    l2Data["vort_true"] = vort_true
    l2Data["div_true"]  = div_true
    l2Data['vort_err']  = l2Data['vorticity'] - l2Data["vort_true"]
    l2Data['div_err']   = l2Data['divergence'] - l2Data["div_true"]
    
    vort_true_fig   = gplt.geoplot(l2Data, "vort_true", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Vort. (fcor)"] ,cblabelcolor='black')
    vort_est_fig    = gplt.geoplot(l2Data, "vorticity", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Vort. estimate (fcor)"] ,cblabelcolor='black')
    vort_err_fig    = gplt.geoplot(l2Data, "vort_err", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Vort. error (fcor)"] ,cblabelcolor='black')
    div_true_fig    = gplt.geoplot(l2Data, "div_true", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Div. (fcor)"] ,cblabelcolor='black')
    div_est_fig     = gplt.geoplot(l2Data, "divergence", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Div. estimate (fcor)"] ,cblabelcolor='black')
    div_err_fig     = gplt.geoplot(l2Data, "div_err", cmap='RdBu', vmin=-2, vmax=2, figsize=figsize, ascending=ascending, db=False, txt=["Div. error (fcor)"] ,cblabelcolor='black')
    
    width = np.round(doc.width*0.32).astype(int)
    vort_true_i = add_fig_to_pdf(vort_true_fig, max_width=width)
    vort_est_i  = add_fig_to_pdf(vort_est_fig, max_width=width)
    vort_err_i  = add_fig_to_pdf(vort_err_fig, max_width=width)
    div_true_i  = add_fig_to_pdf(div_true_fig, max_width=width)
    div_est_i   = add_fig_to_pdf(div_est_fig, max_width=width)
    div_err_i   = add_fig_to_pdf(div_err_fig, max_width=width)
        
    # Create a table for images
    data = [[vort_true_i, vort_est_i, vort_err_i]]
    table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    
    elements.append(PageBreak())
    elements.append(Paragraph("<b>Relative vorticity</b>", styles["Heading2"]))
    elements.append(table)
    elements.append(Spacer(1, 5))
    
    
    # Create a table for images
    data = [[div_true_i, div_est_i, div_err_i]]
    table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(Paragraph("<b>Relative divergence</b>", styles["Heading2"]))
    elements.append(table)
    
    
    # === Cost functions ===
    nrcs_cost_fig  = gplt.geoplot(l2Data, "j1a", cmap='viridis', vmin=0, vmax=3, figsize=figsize, ascending=ascending, db=True, txt=["NRCS cost"] ,cblabelcolor='black' )
    imacs_cost_fig = gplt.geoplot(l2Data, "j1b", cmap='viridis', vmin=0, vmax=3, figsize=figsize, ascending=ascending, db=True, txt=["MACS cost"] ,cblabelcolor='black' )
    dop_cost_fig = gplt.geoplot(l2Data, "j1c", cmap='viridis', vmin=0, vmax=3, figsize=figsize, ascending=ascending, db=True, txt=["Doppler cost"] ,cblabelcolor='black' )
    prior_cost_fig = gplt.geoplot(l2Data, "j1d0", cmap='viridis', vmin=0, vmax=3, figsize=figsize, ascending=ascending, db=True, txt=["Prior cost"] ,cblabelcolor='black' )
    
    width = np.round(doc.width*0.32).astype(int)
    nrcs_cost_i     = add_fig_to_pdf(nrcs_cost_fig, max_width=width)
    if np.allclose(getattr(params_inv,'weight_dop'),0):
        imacs_cost_i    = add_fig_to_pdf(imacs_cost_fig, max_width=width)
    else:
        imacs_cost_i    = add_fig_to_pdf(dop_cost_fig, max_width=width)
    prior_cost_i    = add_fig_to_pdf(prior_cost_fig, max_width=width)
    
    # Create a single row table for tsc images
    data = [[nrcs_cost_i, imacs_cost_i, prior_cost_i]]
    
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    
    # Title
    elements.append(PageBreak())
    elements.append(Paragraph("Cost functions", styles["Heading2"]))
    elements.append(Spacer(1, 5))
    elements.append(table)
    
    # === Wave Doppler ===
    if 'wave_dop' in l2Data:
        wave_dop_ha_fig = gplt.geoplot(l2Data, "wave_dop", sat='HA', cmap='RdBu', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Wave-Doppler HA"] ,cblabelcolor='black')
        wave_dop_s1_fig = gplt.geoplot(l2Data, "wave_dop", sat='S1', cmap='RdBu', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Wave-Doppler S1"] ,cblabelcolor='black')
        wave_dop_hb_fig = gplt.geoplot(l2Data, "wave_dop", sat='HB', cmap='RdBu', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Wave-Doppler HB"] ,cblabelcolor='black')
        
        width = np.round(doc.width*0.32).astype(int)
        wave_dop_ha_i   = add_fig_to_pdf(wave_dop_ha_fig, max_width=width)
        wave_dop_s1_i   = add_fig_to_pdf(wave_dop_s1_fig, max_width=width)
        wave_dop_hb_i   = add_fig_to_pdf(wave_dop_hb_fig, max_width=width)
        
        # Create a single row table for tsc images
        data = [[wave_dop_ha_i, wave_dop_s1_i, wave_dop_hb_i]]
        
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        
        # Title
        elements.append(Paragraph("Wave-Doppler (single-pol estimate)", styles["Heading2"]))
        elements.append(Spacer(1, 5))
        elements.append(table)

        # === Fwd Model ===
        elements.append(PageBreak())
        elements.append(Paragraph("Forward model", styles['Heading1']))
        
        int_data = xr.open_dataset(int_path)
        int_data['fetch'] = int_data['fetch']/1e3 
        
        # k_p
        kp      = gplt.geoplot(int_data, "k_p", cmap='viridis', vmin=0, vmax=0.3, figsize=figsize, ascending=ascending, db=False, txt=["kp (rad/m)"],cblabelcolor='black')
        
        # Fetch
        fetch   = gplt.geoplot(int_data, "fetch", cmap='plasma', vmin=0, vmax=1e3, figsize=figsize, ascending=ascending, db=False, txt=["Fetch (km)"],cblabelcolor='black')
        
        # Wave-breaking
        q       = gplt.geoplot(int_data, "q", cmap='magma', vmin=0, vmax=0.1, figsize=figsize, ascending=ascending, db=False, txt=["q"],cblabelcolor='black')
        
        # Significant wave height
        hs      = gplt.geoplot(int_data, "Hs", cmap='viridis', vmin=0, vmax=4, figsize=figsize, ascending=ascending, db=False, txt=["Hs (m)"], cblabelcolor='black')
        
        width   = np.round(doc.width*0.32).astype(int)
        kp_i    = add_fig_to_pdf(kp, max_width=width)
        fetch_i = add_fig_to_pdf(fetch, max_width=width)
        q_i     = add_fig_to_pdf(q, max_width=width)
        hs_i    = add_fig_to_pdf(hs, max_width=width)
        
        # Create a table for images
        data = [[fetch_i, kp_i],[q_i, hs_i]]
        table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)

    # === L1 Data ===
    elements.append(PageBreak())
    elements.append(Paragraph("L1 data", styles['Heading1']))
    elements.append(Paragraph("NRCS", styles["Heading2"]))
    
    # Backscatter
    nrcsHAm     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HA', pol='m', vmin=-35, vmax=-25, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "HA (m)"],cblabelcolor='black')
    nrcsS1m     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='S1', pol='m', vmin=-35, vmax=-25, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "S1 (H)"],cblabelcolor='black')
    nrcsHBm     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HB', pol='m', vmin=-35, vmax=-25, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "HB (m)"],cblabelcolor='black')
    nrcsHAM     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HA', pol='M', vmin=-20, vmax=-10, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "HA (M)"],cblabelcolor='black')
    nrcsS1M     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='S1', pol='M', vmin=-20, vmax=-10, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "S1 (V)"],cblabelcolor='black')
    nrcsHBM     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HB', pol='M', vmin=-20, vmax=-10, ascending=ascending, figsize=figsize, db=True, txt=["NRCS (dB)", "HB (M)"],cblabelcolor='black')

    width = np.round(doc.width*0.31).astype(int)
    nrcsHAm_i = add_fig_to_pdf(nrcsHAm, max_width=width)
    nrcsS1m_i = add_fig_to_pdf(nrcsS1m, max_width=width)
    nrcsHBm_i = add_fig_to_pdf(nrcsHBm, max_width=width)
    nrcsHAM_i = add_fig_to_pdf(nrcsHAM, max_width=width)
    nrcsS1M_i = add_fig_to_pdf(nrcsS1M, max_width=width)
    nrcsHBM_i = add_fig_to_pdf(nrcsHBM, max_width=width)

    # Create a two row table for nrcs images
    data = [[nrcsHAm_i, nrcsS1m_i, nrcsHBm_i],[nrcsHAM_i, nrcsS1M_i, nrcsHBM_i]]
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)
    
    # Pol decomposition
    if getattr(params_inv,'pol') == 'dual':
        int_data = xr.open_dataset(int_path)
        l2Data['wave_dop_err'] = l2Data['wave_dop_dp'] - int_data['wave_dop'].sel(pol='M')
        elements.append(PageBreak())
        elements.append(Paragraph("NRCS Decomposition", styles["Heading2"]))
        
        # Bragg scattering
        braggHA     = gplt.geoplot(l2Data, "nrcs_bragg", cmap='gray', sat='HA', vmin=-25, vmax=-10, ascending=ascending, figsize=figsize, db=True, txt=["NRCS Bragg (dB)", "HA (MM)"],cblabelcolor='black')
        braggHB     = gplt.geoplot(l2Data, "nrcs_bragg", cmap='gray', sat='HB', vmin=-25, vmax=-10, ascending=ascending, figsize=figsize, db=True, txt=["NRCS Bragg (dB)", "HB (MM)"],cblabelcolor='black')
        
        # Specular scattering (wave-breaking)
        sHA         = gplt.geoplot(l2Data, "nrcs_s", cmap='gray', sat='HA', vmin=-25, vmax=-15, ascending=ascending, figsize=figsize, db=True, txt=["NRCS spec (dB)", "HA"],cblabelcolor='black')
        sHB         = gplt.geoplot(l2Data, "nrcs_s", cmap='gray', sat='HB', vmin=-25, vmax=-15, ascending=ascending, figsize=figsize, db=True, txt=["NRCS spec (dB)", "HB"],cblabelcolor='black')
        
        # Cross-pol
        MmHA        = gplt.geoplot(l2Data, "nrcs_Mm", cmap='gray', sat='HA', vmin=-40, vmax=-30, ascending=ascending, figsize=figsize, db=True, txt=["NRCS cross (dB)", "HA (Mm)"],cblabelcolor='black')
        MmHB        = gplt.geoplot(l2Data, "nrcs_Mm", cmap='gray', sat='HB', vmin=-40, vmax=-30, ascending=ascending, figsize=figsize, db=True, txt=["NRCS cross (dB)", "HB (Mm)"],cblabelcolor='black')

        width = np.round(doc.width*0.31).astype(int)
        braggHA_i   = add_fig_to_pdf(braggHA, max_width=width)
        braggHB_i   = add_fig_to_pdf(braggHB, max_width=width)
        sHA_i       = add_fig_to_pdf(sHA, max_width=width)
        sHB_i       = add_fig_to_pdf(sHB, max_width=width)
        MmHA_i      = add_fig_to_pdf(MmHA, max_width=width)
        MmHB_i      = add_fig_to_pdf(MmHB, max_width=width)

        # Create a two row table for nrcs images
        data = [[braggHA_i, sHA_i, MmHA_i], [braggHB_i, sHB_i, MmHB_i]]
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
        
        elements.append(PageBreak())
        elements.append(Paragraph("Polarimetric wave-Doppler estimation", styles["Heading2"]))
        
        wd_pol_HA_true = gplt.geoplot(int_data, "wave_dop", cmap='RdBu', sat='HA', pol='M', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Wave-Dop (Hz)", "HA"], cblabelcolor='black')
        wd_pol_HB_true = gplt.geoplot(int_data, "wave_dop", cmap='RdBu', sat='HB', pol='M', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Wave-Dop (Hz)", "HB"], cblabelcolor='black')
        wd_pol_HA = gplt.geoplot(l2Data, "wave_dop_dp", cmap='RdBu', sat='HA', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Est. wave-Dop (Hz)", "HA"], cblabelcolor='black')
        wd_pol_HB = gplt.geoplot(l2Data, "wave_dop_dp", cmap='RdBu', sat='HB', vmin=-30, vmax=30, ascending=ascending, figsize=figsize, db=False, txt=["Est. wave-Dop (Hz)", "HB"], cblabelcolor='black')
        wd_pol_HA_err = gplt.geoplot(l2Data, "wave_dop_err", cmap='RdBu', sat='HA', vmin=-10, vmax=10, ascending=ascending, figsize=figsize, db=False, txt=["Err wave-Dop (Hz)", "HA"], cblabelcolor='black')
        wd_pol_HB_err = gplt.geoplot(l2Data, "wave_dop_err", cmap='RdBu', sat='HB', vmin=-10, vmax=10, ascending=ascending, figsize=figsize, db=False, txt=["Err wave-Dop (Hz)", "HB"], cblabelcolor='black')

        wd_pol_HA_i = add_fig_to_pdf(wd_pol_HA, max_width=width)
        wd_pol_HB_i = add_fig_to_pdf(wd_pol_HB, max_width=width)
        wd_pol_HA_true_i = add_fig_to_pdf(wd_pol_HA_true, max_width=width)
        wd_pol_HB_true_i = add_fig_to_pdf(wd_pol_HB_true, max_width=width)
        wd_pol_HA_err_i = add_fig_to_pdf(wd_pol_HA_err, max_width=width)
        wd_pol_HB_err_i = add_fig_to_pdf(wd_pol_HB_err, max_width=width)
        
        # Create table for images
        data = [
            [wd_pol_HA_true_i, wd_pol_HA_i, wd_pol_HA_err_i],
            [wd_pol_HB_true_i, wd_pol_HB_i, wd_pol_HB_err_i],
        ]
        table = Table(data, colWidths=[width, width, width])
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)

    # Doppler
    elements.append(PageBreak())
    elements.append(Paragraph("Doppler", styles['Heading2']))
    
    dop_path    = os.path.join(run_dir,'L1b',dop_file)
    dopData     = xr.open_dataset(dop_path)
    dopHAm      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HA', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HA (m)"], cblabelcolor='black')
    dopS1m      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='S1', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "S1 (H)"], cblabelcolor='black')
    dopHBm      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HB', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HB (m)"], cblabelcolor='black')
    dopHAM      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HA', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HA (M)"], cblabelcolor='black')
    dopS1M      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='S1', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "S1 (V)"], cblabelcolor='black')
    dopHBM      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HB', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HB (M)"], cblabelcolor='black')

    width = np.round(doc.width*0.32).astype(int)
    dopHAm_i = add_fig_to_pdf(dopHAm, max_width=width)
    dopS1m_i = add_fig_to_pdf(dopS1m, max_width=width)
    dopHBm_i = add_fig_to_pdf(dopHBm, max_width=width)
    dopHAM_i = add_fig_to_pdf(dopHAM, max_width=width)
    dopS1M_i = add_fig_to_pdf(dopS1M, max_width=width)
    dopHBM_i = add_fig_to_pdf(dopHBM, max_width=width)

    # Create a two row table for dop images
    data = [[dopHAm_i, dopS1m_i, dopHBm_i],[dopHAM_i, dopS1M_i, dopHBM_i]]
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)


    # IMACS
    elements.append(PageBreak())
    elements.append(Paragraph("IMACS", styles['Heading2']))
    
    imacs_path = os.path.join(run_dir,'L1c',imacs_file)
    imacsData = xr.open_dataset(imacs_path)
    if 'macs' in imacsData.data_vars:
        imacsData = imacsData.assign({'imacs': (('az','grg','sat','pol'), imacsData.imacs.values['i'])})
    imacsHAM = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='HA', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "HA (M)"], cblabelcolor='black')
    imacsS1M = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='S1', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "S1 (V)"], cblabelcolor='black')
    imacsHBM = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='HB', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "HB (M)"], cblabelcolor='black')

    imacsHAM_i = add_fig_to_pdf(imacsHAM, max_width=width)
    imacsS1M_i = add_fig_to_pdf(imacsS1M, max_width=width)
    imacsHBM_i = add_fig_to_pdf(imacsHBM, max_width=width)
    
    # Create a one row table for imacs images
    data = [[imacsHAM_i, imacsS1M_i, imacsHBM_i]]
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)

    #Cut-off
    elements.append(Paragraph("Azimuth cut-off", styles['Heading2']))
    
    cutoff_path = os.path.join(run_dir,'L1c',cutoff_file)
    cutoffData = xr.open_dataset(cutoff_path)
    
    if 'cutoff' in cutoffData:
            cutoffData = cutoffData.rename_vars({'cutoff':'cut_off'})
    
    cutoffHAM = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='HA', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "HA (M)"], cblabelcolor='black')
    cutoffS1M = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='S1', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "S1 (V)"], cblabelcolor='black')
    cutoffHBM = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='HB', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "HB (M)"], cblabelcolor='black')

    cutoffHAM_i = add_fig_to_pdf(cutoffHAM, max_width=width)
    cutoffS1M_i = add_fig_to_pdf(cutoffS1M, max_width=width)
    cutoffHBM_i = add_fig_to_pdf(cutoffHBM, max_width=width)
    
    # Create a one row table for cutoff images
    data = [[cutoffHAM_i, cutoffS1M_i, cutoffHBM_i]]
    table = Table(data, colWidths=[width, width, width])  # same widths as max_width
    table.setStyle(TableStyle([
        ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
        ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
        ('LEFTPADDING', (0,0), (-1,-1), 0),
        ('RIGHTPADDING', (0,0), (-1,-1), 0),
        ('TOPPADDING', (0,0), (-1,-1), 0),
        ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    ]))
    elements.append(table)
    
    # === Residuals ===
    
    if getattr(params_inv, 'save_residuals'): 
        elements.append(PageBreak())
        elements.append(Paragraph("Residuals", styles['Heading1']))
        
        elements.append(Paragraph("Prior", styles['Heading2']))
        u0_err_fig = gplt.geoplot(l2Data, "u0_err", cmap='RdBu', vmin=-1, vmax=1, ascending=ascending, figsize=figsize, basedata=None,txt=["U0 residual (m/s)"], cblabelcolor='black')
        v0_err_fig = gplt.geoplot(l2Data, "v0_err", cmap='RdBu', vmin=-1, vmax=1, ascending=ascending, figsize=figsize, basedata=None,txt=["V0 residual (m/s)"], cblabelcolor='black')
        u0_err_i = add_fig_to_pdf(u0_err_fig, max_width=width)
        v0_err_i = add_fig_to_pdf(v0_err_fig, max_width=width)
        
        # Create table for images
        data = [[u0_err_i, v0_err_i]]
        table = Table(data, colWidths=[width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
    
        elements.append(PageBreak())
        elements.append(Paragraph("NRCS", styles['Heading2']))
        nrcsHA_err_fig = gplt.geoplot(l2Data, "nrcs_err", sat='HA', cmap='RdBu', vmin=-0.01, vmax=0.01, ascending=ascending, figsize=figsize, basedata=None, txt=["NRCS residual", "HA"], cblabelcolor='black')
        nrcsS1_err_fig = gplt.geoplot(l2Data, "nrcs_err", sat='S1', cmap='RdBu', vmin=-0.01, vmax=0.01, ascending=ascending, figsize=figsize, basedata=None, txt=["NRCS residual", "S1"], cblabelcolor='black')
        nrcsHB_err_fig = gplt.geoplot(l2Data, "nrcs_err", sat='HB', cmap='RdBu', vmin=-0.01, vmax=0.01, ascending=ascending, figsize=figsize, basedata=None, txt=["NRCS residual", "HB"], cblabelcolor='black')
        nrcsHA_err_i = add_fig_to_pdf(nrcsHA_err_fig, max_width=width)
        nrcsS1_err_i = add_fig_to_pdf(nrcsS1_err_fig, max_width=width)
        nrcsHB_err_i = add_fig_to_pdf(nrcsHB_err_fig, max_width=width)
        
        # Create table for images
        data = [[nrcsHA_err_i, nrcsS1_err_i, nrcsHB_err_i]]
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
        
        elements.append(Paragraph("Doppler", styles['Heading2']))
        dopHA_err_fig = gplt.geoplot(l2Data, "dop_err", sat='HA', cmap='RdBu', vmin=-20, vmax=20, ascending=ascending, figsize=figsize, basedata=None, txt=["Doppler residual", "HA (Hz)"], cblabelcolor='black')
        dopS1_err_fig = gplt.geoplot(l2Data, "dop_err", sat='S1', cmap='RdBu', vmin=-20, vmax=20, ascending=ascending, figsize=figsize, basedata=None, txt=["Doppler residual", "S1 (Hz)"], cblabelcolor='black')
        dopHB_err_fig = gplt.geoplot(l2Data, "dop_err", sat='HB', cmap='RdBu', vmin=-20, vmax=20, ascending=ascending, figsize=figsize, basedata=None, txt=["Doppler residual", "HB (Hz)"], cblabelcolor='black')
        dopHA_err_i = add_fig_to_pdf(dopHA_err_fig, max_width=width)
        dopS1_err_i = add_fig_to_pdf(dopS1_err_fig, max_width=width)
        dopHB_err_i = add_fig_to_pdf(dopHB_err_fig, max_width=width)
        
        # Create table for images
        data = [[dopHA_err_i, dopS1_err_i, dopHB_err_i]]
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
        
        elements.append(PageBreak())
        elements.append(Paragraph("MACS", styles['Heading2']))
        macsHA_err_fig = gplt.geoplot(l2Data, "macs_err", sat='HA', cmap='RdBu', vmin=-0.5, vmax=0.5, ascending=ascending, figsize=figsize, basedata=None, txt=["MACS residual", "HA (m/s)"], cblabelcolor='black')
        macsS1_err_fig = gplt.geoplot(l2Data, "macs_err", sat='S1', cmap='RdBu', vmin=-0.5, vmax=0.5, ascending=ascending, figsize=figsize, basedata=None, txt=["MACS residual", "S1 (m/s)"], cblabelcolor='black')
        macsHB_err_fig = gplt.geoplot(l2Data, "macs_err", sat='HB', cmap='RdBu', vmin=-0.5, vmax=0.5, ascending=ascending, figsize=figsize, basedata=None, txt=["MACS residual", "HB (m/s)"], cblabelcolor='black')
        macsHA_err_i = add_fig_to_pdf(macsHA_err_fig, max_width=width)
        macsS1_err_i = add_fig_to_pdf(macsS1_err_fig, max_width=width)
        macsHB_err_i = add_fig_to_pdf(macsHB_err_fig, max_width=width)
        
        # Create table for images
        data = [[macsHA_err_i, macsS1_err_i, macsHB_err_i]]
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
        
        elements.append(Paragraph("Cutoff", styles['Heading2']))
        coffHA_err_fig = gplt.geoplot(l2Data, "coff_err", sat='HA', cmap='RdBu', vmin=-50, vmax=50, ascending=ascending, figsize=figsize, basedata=None, txt=["Cutoff residual", "HA (m/s)"], cblabelcolor='black')
        coffS1_err_fig = gplt.geoplot(l2Data, "coff_err", sat='S1', cmap='RdBu', vmin=-50, vmax=50, ascending=ascending, figsize=figsize, basedata=None, txt=["Cutoff residual", "S1 (m/s)"], cblabelcolor='black')
        coffHB_err_fig = gplt.geoplot(l2Data, "coff_err", sat='HB', cmap='RdBu', vmin=-50, vmax=50, ascending=ascending, figsize=figsize, basedata=None, txt=["Cutoff residual", "HB (m/s)"], cblabelcolor='black')
        coffHA_err_i = add_fig_to_pdf(coffHA_err_fig, max_width=width)
        coffS1_err_i = add_fig_to_pdf(coffS1_err_fig, max_width=width)
        coffHB_err_i = add_fig_to_pdf(coffHB_err_fig, max_width=width)
        
        # Create table for images
        data = [[coffHA_err_i, coffS1_err_i, coffHB_err_i]]
        table = Table(data, colWidths=[width, width, width])  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
        
    # === Wave and SAR spectra ===
    
    # elements.append(PageBreak())
    # elements.append(Paragraph("Wave spectra", styles['Heading2']))
    
    # # Find two locations to plot: low error and high error
    # p20, p80    = np.nanpercentile(np.abs(l2Data["u10s_err"]), [20, 80])
    # idx20       = np.unravel_index(np.nanargmin(np.abs(l2Data["u10s_err"].values - p20)), l2Data["u10s_err"].shape)
    # idx80       = np.unravel_index(np.nanargmin(np.abs(l2Data["u10s_err"].values - p80)), l2Data["u10s_err"].shape)

    # grg20       = l2Data["u10s_err"].grg[idx20[1]].item()
    # az20        = l2Data["u10s_err"].az[idx20[0]].item()
    # grg80       = l2Data["u10s_err"].grg[idx80[1]].item()
    # az80        = l2Data["u10s_err"].az[idx80[0]].item()
    # lat20       = l2Data['latitude'].sel(grg=grg20,az=az20).values
    # lon20       = l2Data['longitude'].sel(grg=grg20,az=az20).values
    # lat80       = l2Data['latitude'].sel(grg=grg80,az=az80).values
    # lon80       = l2Data['longitude'].sel(grg=grg80,az=az80).values

    # Read wave spectra
    # ws          = scene_tools.read_wave_spectra(params_fwd, rot_angle=np.mean(rot_angle))
    # ws20_fig    = wsplt.plot_polar_efth(ws,lat=lat20,lon=lon20,style='nautical',db=True, vmin=-40, vmax=-10)
    # ws80_fig    = wsplt.plot_polar_efth(ws,lat=lat80,lon=lon80,style='nautical',db=True, vmin=-40, vmax=-10)
    
    # # Read SAR cross-spectra
    # if 'ICSM' in getattr(params_fwd, 'l1_variables'):
    #     imacs_path      = os.path.join(run_dir,'L1c',icsm_file) 
    #     xspec           = xr.open_dataset(imacs_path,chunks={})
    #     lat             = xspec['latitude'].values
    #     lon             = xspec['longitude'].values
    #     dist            = (lat - lat20)**2 + (lon - lon20)**2
    #     idx             = dist.argmin()
    #     j_idx, i_idx    = np.unravel_index(idx, dist.shape)
    #     wsplt.plot_sar_spec(xspec,'crspec',i_idx,j_idx,'HA','M',halved=True)
    
    # ws20_i = add_fig_to_pdf(ws20_fig, max_width=width*0.8)
    # ws80_i = add_fig_to_pdf(ws80_fig, max_width=width*0.8)
    
    # Create table for images
    # data = [[ws20_i, ws80_i]]
    # table = Table(data, colWidths=[width, width])  # same widths as max_width
    # table.setStyle(TableStyle([
    #     ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
    #     ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
    #     ('LEFTPADDING', (0,0), (-1,-1), 0),
    #     ('RIGHTPADDING', (0,0), (-1,-1), 0),
    #     ('TOPPADDING', (0,0), (-1,-1), 0),
    #     ('BOTTOMPADDING', (0,0), (-1,-1), 0),
    # ]))
    # elements.append(table)
    
    # === Print forward model parameter file values ===
    elements.append(PageBreak())
    styles = getSampleStyleSheet()
    normal = styles["BodyText"]
    elements.append(Paragraph("Forward model parameters", styles['Heading2']))
    if getattr(params_fwd,'spec_file') is None:
        setattr(params_fwd,'spec_file','None')
    if getattr(params_fwd,'wind_is_u10s','True'):
        wind_type = 'U10s'
    else:
        wind_type = 'U10'
    data_table = [
        ["Parameter", "Value"],
        [Paragraph("main_path", normal), Paragraph(getattr(params_fwd,'main_path'), normal)],
        [Paragraph("mission_config_file", normal), Paragraph(getattr(params_fwd,'mission_config_file'), normal)],
        [Paragraph("spec_file", normal), Paragraph(getattr(params_fwd,'spec_file'), normal)],
        [Paragraph("scene_file", normal), Paragraph(getattr(params_fwd,'scene_file'), normal)],
        [Paragraph("wind_type", normal), Paragraph(wind_type, normal)],
        [Paragraph("run_name", normal), Paragraph(getattr(params_fwd,'run_name'), normal)],
        [Paragraph("l1_variables", normal), Paragraph(f'{getattr(params_fwd,'l1_variables')}', normal)],
        [Paragraph("rx_ipc_name", normal), Paragraph(getattr(params_fwd,'rx_ipc_name'), normal)],
        [Paragraph("rx_cpc_name", normal), Paragraph(getattr(params_fwd,'rx_cpc_name'), normal)],
        [Paragraph("inc_near", normal), Paragraph(f'{getattr(params_fwd,'inc_near')}', normal)],
        [Paragraph("mode", normal), Paragraph(getattr(params_fwd,'mode'), normal)],
        [Paragraph("txpol", normal), Paragraph(getattr(params_fwd,'txpol'), normal)],
        [Paragraph("rxpolbase", normal), Paragraph(getattr(params_fwd,'rxpolbase'), normal)],
        [Paragraph("clock_err_bw", normal), Paragraph(f'{getattr(params_fwd,'clock_err_bw')}', normal)],
        [Paragraph("clock_err_power", normal), Paragraph(f'{getattr(params_fwd,'clock_err_power')}', normal)],
        [Paragraph("scenario", normal), Paragraph(getattr(params_fwd,'scenario'), normal)],
        [Paragraph("model_reader", normal), Paragraph(getattr(params_fwd,'model_reader'), normal)],
        [Paragraph("rot_angle", normal), Paragraph(f'{getattr(params_fwd,'rot_angle')}', normal)],
        [Paragraph("sizeaz", normal), Paragraph(f'{getattr(params_fwd,'sizeaz')}', normal)],
        [Paragraph("sizer", normal), Paragraph(f'{getattr(params_fwd,'sizer')}', normal)],
        [Paragraph("add_current_Doppler", normal), Paragraph(f'{getattr(params_fwd,'add_current_Doppler')}', normal)],
        # [Paragraph("time", normal), Paragraph(f'{getattr(params_fwd,'time')}', normal)],
        [Paragraph("spec_run", normal), Paragraph(getattr(params_fwd,'spec_run'), normal)],
        [Paragraph("spec_model", normal), Paragraph(getattr(params_fwd,'spec_model'), normal)],
        # [Paragraph("read_from_netcdf", normal), Paragraph(getattr(params_fwd,'read_from_netcdf'), normal)],
        # [Paragraph("swan_as_nc", normal), Paragraph(getattr(params_fwd,'swan_as_nc'), normal)],
        [Paragraph("lambda_min", normal), Paragraph(f'{getattr(params_fwd,'lambda_min')}', normal)],
        [Paragraph("lambda_max", normal), Paragraph(f'{getattr(params_fwd,'lambda_max')}', normal)],
        [Paragraph("n_k", normal), Paragraph(f'{getattr(params_fwd,'n_k')}', normal)],
        [Paragraph("SAR_spectra_lambda_max", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_lambda_max')}', normal)],
        [Paragraph("spec_samp", normal), Paragraph(f'{getattr(params_fwd,'spec_samp')}', normal)],
        [Paragraph("SAR_spectra_looks", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_looks')}', normal)],
        [Paragraph("SAR_spectra_dT", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_dT',0.075)}', normal)],
        [Paragraph("SAR_spectra_noise", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_noise')}', normal)],
        # [Paragraph("swell", normal), Paragraph(f'{getattr(params_fwd,'swell')}', normal)],
        [Paragraph("spec_type_doppler_backscatter", normal), Paragraph(getattr(params_fwd,'spec_type_doppler_backscatter'), normal)],
        [Paragraph("spec_type_imacs_cutoff", normal), Paragraph(getattr(params_fwd,'spec_type_imacs_cutoff'), normal)],
        [Paragraph("k_l", normal), Paragraph(f'{getattr(params_fwd,'k_l')}', normal)],
    ]
    table = Table(data_table,colWidths=[0.35*doc.width, 0.65*doc.width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    elements.append(table)

    # === Print inversion parameter file values ===
    elements.append(PageBreak())
    styles = getSampleStyleSheet()
    normal = styles["BodyText"]
    elements.append(Paragraph("Inversion parameters", styles['Heading2']))
    data_table = [
        ["Parameter", "Value"],
        [Paragraph("fwd_model_dir", normal), Paragraph(getattr(params_inv,'fwd_model_dir'), normal)],
        [Paragraph("run_name", normal), Paragraph(getattr(params_inv,'run_name'), normal)],
        [Paragraph("mission_config_file", normal), Paragraph(getattr(params_inv,'mission_config_file'), normal)],
        [Paragraph("lut_directory", normal), Paragraph(getattr(params_inv,'lut_directory'), normal)],
        [Paragraph("lut_pattern", normal), Paragraph(getattr(params_inv,'lut_pattern'), normal)],
        [Paragraph("fwd_config_file", normal), Paragraph(getattr(params_inv,'fwd_config_file'), normal)],
        [Paragraph("input_wind_type", normal), Paragraph('U10s' if getattr(params_fwd,'wind_is_u10s',True) else 'U10', normal)],
        [Paragraph("pol", normal), Paragraph(getattr(params_inv,'pol'), normal)],
        [Paragraph("sigma_imacs", normal), Paragraph(f'{getattr(params_inv,'sigma_imacs')}', normal)],
        [Paragraph("sigma_norm0", normal), Paragraph(f'{getattr(params_inv,'sigma_norm0')}', normal)],
        [Paragraph("pyramid_factor", normal), Paragraph(f'{getattr(params_inv,'pyramid_factor')}', normal)],
        [Paragraph("threshold_cost", normal), Paragraph(f'{getattr(params_inv,'threshold_cost')}', normal)],
        [Paragraph("weight_nrcs", normal), Paragraph(f'{getattr(params_inv,'weight_nrcs')}', normal)],
        [Paragraph("weight_dop", normal), Paragraph(f'{getattr(params_inv,'weight_dop')}', normal)],
        [Paragraph("weight_imacs", normal), Paragraph(f'{getattr(params_inv,'weight_imacs')}', normal)],
        [Paragraph("no_iwa", normal), Paragraph(f'{getattr(params_inv,'no_iwa')}', normal)],
        [Paragraph("duv", normal), Paragraph(f'{getattr(params_inv,'duv')}', normal)],
        [Paragraph("dinc", normal), Paragraph(f'{getattr(params_inv,'dinc')}', normal)],
        [Paragraph("diwa", normal), Paragraph(f'{getattr(params_inv,'diwa')}', normal)],
        [Paragraph("filt_dop", normal), Paragraph(f'{getattr(params_inv,'filt_dop')}', normal)],
        [Paragraph("filter_l1c", normal), Paragraph(f'{getattr(params_inv,'filter_l1c')}', normal)],
        [Paragraph("filt_cutoff", normal), Paragraph(f'{getattr(params_inv,'filt_cutoff')}', normal)],
        [Paragraph("filt_macs", normal), Paragraph(f'{getattr(params_inv,'filt_macs')}', normal)],
        [Paragraph("filt_type", normal), Paragraph(f'{getattr(params_inv,'filt_type')}', normal)],
        [Paragraph("filt_tsc_grad", normal), Paragraph(f'{getattr(params_inv,'filt_tsc_grad')}', normal)],
        [Paragraph("sigma_tsc_grad", normal), Paragraph(f'{getattr(params_inv,'sigma_tsc_grad')}', normal)],
    ]
    table = Table(data_table,colWidths=[0.25*doc.width, 0.75*doc.width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    elements.append(table)

    elements.append(PageBreak())
    elements.append(Paragraph("Mission configuration parameters", styles["Heading2"]))
    elements.append(_mission_config_table(
        getattr(params_inv, 'mission_config_file'), params_inv, doc, styles
    ))

    # === Build PDF ===
    doc.build(elements)
    print(f"PDF report created: {output_pdf}")
    
    
def _wv_spectra_settings_table(params_fwd, doc, styles):
    """Table of the settings that set the resolution and noise of the WV SAR spectra.

    Shows the spatial extent of one spectrum, ``SAR_spectra_lambda_max`` with the
    spectral resolution it gives, the number of looks and the look separation ``dT``
    of the cross-spectra, each with a short explanation.

    Returns
    -------
    reportlab.platypus.Table
    """
    small       = ParagraphStyle('small', parent=styles['BodyText'], fontSize=8, leading=10)
    lambda_max  = float(getattr(params_fwd, 'SAR_spectra_lambda_max'))
    n           = float(getattr(params_fwd, 'SAR_spectra_looks'))
    dT          = float(getattr(params_fwd, 'SAR_spectra_dT', 0.075))
    cell_size   = getattr(params_fwd, 'SAR_spectra_cell_size', None)
    if cell_size is None:
        extent, n_text = "n/a", "set in the configuration"
    else:
        extent = f"{cell_size[0] / 1e3:g} km × {cell_size[1] / 1e3:g} km (az × grg)"
        n_text = (f"({cell_size[0] / 1e3:g} km / {lambda_max / 1e3:g} km) × "
                  f"({cell_size[1] / 1e3:g} km / {lambda_max / 1e3:g} km)")
    rows = [
        ["Setting", "Value", "Meaning"],
        ["Spatial extent", extent,
         "Area of one spectrum: one Sentinel-1 WV imagette."],
        ["SAR_spectra_lambda_max", f"{lambda_max:g} m",
         f"Size of the square tile each spectrum is modelled on (longest resolved wavelength). "
         f"Spectral resolution Δk = 2π / {lambda_max:g} m = {2 * np.pi / lambda_max:.2e} rad/m."],
        ["Number of looks n", f"{n:g}",
         f"Independent tiles averaged in one spectrum: {n_text}. The noise standard deviation "
         f"of each spectral bin is the expected spectrum (with its speckle bias) divided by √n."],
        ["SAR_spectra_dT", f"{dT:g} s",
         "Time separation between the two looks of the cross-spectra (ICSM)."],
    ]
    data  = [[Paragraph(str(c), small) for c in r] for r in rows]
    table = Table(data, colWidths=[0.25 * doc.width, 0.22 * doc.width, 0.53 * doc.width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    return table


def _wv_vignette_pages(params_fwd, icsm_path, doc, styles, n_per_swath=4, k_lim=0.1):
    """Report pages for a sparse Sentinel-1 wave mode run (``wv_mode_ifremer`` reader).

    One page per WV swath (wv1, wv2), each with up to ``n_per_swath`` imagettes spread
    evenly over the run. Each imagette is shown as a row: its WW3 efth(f, theta) as a
    polar plot in the imagette's radar frame (0 = range, 90 deg = azimuth, direction
    waves travel towards) with the wind direction as an arrow, and the magnitude of the
    HA, S1 and HB image cross-spectra on (kx = ground range, ky = azimuth), received in
    M for transmit V and in m for transmit H. All are limited to ``|k| <= k_lim``
    (rad/m), i.e. the corresponding frequency for efth.

    Returns
    -------
    tuple[list, list]
        ReportLab flowables: a map of the simulated imagettes with the plotted ones
        highlighted, and the spectra pages.
    """
    if getattr(params_fwd, 'compress_icsm', True):
        icsm = read_tools.reconstruct_compressed_icsm(icsm_path, vars=["crspec_r", "crspec_i"])
    else:
        icsm = xr.open_dataset(icsm_path)
    stations = xr.open_dataset(getattr(params_fwd, 'spec_file'))

    # Receive polarization M with transmit V, m with transmit H (for S1, M = V and m = H)
    txpol   = str(getattr(params_fwd, 'txpol')).strip().upper()
    pol     = 'M' if txpol == 'V' else 'm'
    sats    = ('HA', 'S1', 'HB')
    xspec   = np.abs(icsm.crspec_r.sel(pol=pol) + 1j * icsm.crspec_i.sel(pol=pol))   # (az, grg, sat, kx, ky)

    kx, ky  = icsm.kx.values, icsm.ky.values

    station = icsm.station.values                                       # (az, grg), -1 if empty
    # Masked cells are NaN everywhere; compression also sets NaN outside the cut-off mask
    valid   = (station >= 0) & np.isfinite(xspec.sel(sat='S1')).any(('kx', 'ky')).values

    # Imagettes to plot: up to n_per_swath per swath, spread evenly over the run
    swaths  = ('wv1', 'wv2')
    picks   = {}
    for j in range(len(swaths)):
        rows = np.flatnonzero(valid[:, j])
        picks[j] = rows[np.unique(np.round(np.linspace(0, rows.size - 1, min(n_per_swath, rows.size))).astype(int))] \
            if rows.size else rows

    # Map of the simulated imagettes, plotted ones highlighted
    fig = plt.figure(figsize=(8, 4.5))
    ax  = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    sim = stations.sel(station=station[valid])
    # Zoom to the imagettes, with a margin; global if they span most of the globe
    lon0, lon1 = float(sim.lon.min()) - 15, float(sim.lon.max()) + 15
    lat0, lat1 = float(sim.lat.min()) - 15, float(sim.lat.max()) + 15
    if lon1 - lon0 > 300:
        ax.set_global()
    else:
        ax.set_extent([max(lon0, -180), min(lon1, 180), max(lat0, -90), min(lat1, 90)], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='lightgrey', zorder=0)
    ax.coastlines(resolution='110m', linewidth=0.4)
    ax.gridlines(draw_labels=True, linewidth=0.3, color='grey', alpha=0.5)
    ax.scatter(sim.lon, sim.lat, s=4, color='tab:blue', transform=ccrs.PlateCarree(),
               label=f'simulated ({int(valid.sum())})', zorder=2)
    for j, (swath, color) in enumerate(zip(swaths, ('tab:red', 'tab:orange'))):
        if picks[j].size == 0:
            continue
        sel = stations.sel(station=station[picks[j], j])
        ax.scatter(sel.lon, sel.lat, s=40, facecolor='none', edgecolor=color, linewidth=1.5,
                   transform=ccrs.PlateCarree(), label=f'plotted {swath.upper()}', zorder=3)
        # WV2 lies on the other side of the track: label wv1 to the right, wv2 to the left
        dx, ha = (6, 'left') if swath == 'wv1' else (-6, 'right')
        for s, lo, la in zip(sel.station.values, sel.lon.values, sel.lat.values):
            ax.annotate(str(int(s)), xy=(float(lo), float(la)), xycoords=ccrs.PlateCarree()._as_mpl_transform(ax),
                        xytext=(dx, 0), textcoords='offset points', fontsize=6, ha=ha, va='center',
                        color=color, zorder=4)
    ax.legend(loc='lower left', fontsize=7)
    ax.set_title(f"Simulated imagettes ({'ascending' if str(getattr(params_fwd, 'ascending')) == 'True' else 'descending'}, "
                 f"transmit {txpol})", fontsize=9)
    map_elements = [Paragraph("Simulated imagettes", styles['Heading2']),
                    add_fig_to_pdf(fig, max_width=doc.width, max_height=doc.height / 2, adjust=False),
                    Paragraph("SAR spectra settings", styles['Heading2']),
                    _wv_spectra_settings_table(params_fwd, doc, styles)]

    elements = []
    for j, swath in enumerate(swaths):
        elements.append(PageBreak())
        elements.append(Paragraph(f"WW3 spectra and ICSM: {swath.upper()}, transmit {txpol}", styles['Heading2']))
        pick = picks[j]
        if pick.size == 0:
            elements.append(Paragraph("No valid imagettes.", styles['BodyText']))
            continue

        f_max   = np.sqrt(9.81 * k_lim) / (2 * np.pi)                  # frequency of k_lim
        col_w   = [0.28 * doc.width, 0.72 * doc.width]
        row_gap = 14                                                    # points between rows
        cell_h  = (doc.height - 60) / n_per_swath - row_gap
        rows    = []
        for i in pick:
            st      = stations.sel(station=station[i, j])
            freq    = st.freq.values
            efth    = st.efth.values                                   # m2 s rad-1, going-to, clockwise from N
            hs      = 4 * np.sqrt(np.sum(efth * np.gradient(freq)[:, None]) * np.radians(np.abs(st.dir.values[1] - st.dir.values[0])))
            u10     = np.hypot(float(st.u10), float(st.v10))
            time    = np.datetime_as_string(st.sar_time.values, unit='m').replace('T', ' ')

            # efth and wind in the radar frame (as in make_SAR_spectra): angle from +range
            # (kx) towards +azimuth (ky); waves travel towards, wind blows towards
            heading  = float(st.heading)
            ws_radar = st[['efth']].assign_coords(dir=(90 - st.dir + heading) % 360).sortby('dir')
            wind_to  = np.degrees(np.arctan2(float(st.u10), float(st.v10)))   # clockwise from N
            efth_fig = wsplt.plot_polar_efth(ws_radar, figsize=(5, 4), rad_lims=(0, f_max),
                                             vmin=0, vmax=float(efth.max()),
                                             plotVec=np.radians((90 - wind_to + heading) % 360))
            ax0, cax = efth_fig.axes[0], efth_fig.axes[1]
            ax0.set_xticks(np.radians([0, 90, 180, 270]))
            ax0.set_xticklabels(['grg', 'az', '', ''])
            ax0.set_title(f"WW3 efth, station {int(station[i, j])}, {time}\nHs {hs:.1f} m, U10 {u10:.1f} m/s",
                          fontsize=9, pad=14)
            cax.set_ylabel('efth (m$^2$ Hz$^{-1}$ rad$^{-1}$)')
            efth_fig.subplots_adjust(top=0.8, bottom=0.05, left=0.05, right=0.8)
            pos = cax.get_position()                                   # clear of the 'grg' label
            cax.set_position((pos.x0 + 0.08, pos.y0, pos.width, pos.height))

            # HA, S1, HB |ICSM| on a shared colour scale, one colour bar on the right
            spec     = {sat: np.nan_to_num(xspec.sel(sat=sat).isel(az=i, grg=j).values.T) for sat in sats}
            in_view  = np.ix_((ky >= -k_lim) & (ky <= k_lim), (kx >= -k_lim) & (kx <= k_lim))
            vmax     = max(float(spec[sat][in_view].max()) for sat in sats)
            icsm_fig, axes = plt.subplots(1, len(sats), figsize=(10, 3.4), sharey=True)
            for ax1, sat in zip(axes, sats):
                mesh = ax1.pcolormesh(kx, ky, spec[sat], shading='auto', cmap='viridis', vmin=0, vmax=vmax)
                # S1 receives in its H/V basis (m = H, M = V); the companions in m/M
                rx = ('V' if pol == 'M' else 'H') if sat == 'S1' else pol
                ax1.set_title(f"{sat} |ICSM|, receive {rx}", fontsize=10)
                ax1.set_xlim(-k_lim, k_lim)
                ax1.set_ylim(-k_lim, k_lim)
                ax1.set_aspect('equal')
                ax1.set_xlabel('kx, grg (rad/m)', fontsize=9)
                ax1.set_xticks(np.linspace(-k_lim, k_lim, 5))
                ax1.set_yticks(np.linspace(-k_lim, k_lim, 5))
                ax1.tick_params(labelsize=7)
            axes[0].set_ylabel('ky, az (rad/m)', fontsize=9)
            icsm_fig.subplots_adjust(left=0.07, right=0.9, bottom=0.15, top=0.88, wspace=0.12)
            cb = icsm_fig.colorbar(mesh, cax=icsm_fig.add_axes((0.915, 0.15, 0.012, 0.73)))
            cb.set_label('|ICSM|', fontsize=9)
            cb.ax.tick_params(labelsize=7)

            rows.append([add_fig_to_pdf(efth_fig, max_width=col_w[0], max_height=cell_h, adjust=False),
                         add_fig_to_pdf(icsm_fig, max_width=col_w[1], max_height=cell_h, adjust=False)])

        table = Table(rows, colWidths=col_w, hAlign='CENTER')
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('ALIGN', (0,0), (-1,-1), 'CENTER'),
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), row_gap),
        ]))
        elements.append(table)
    return map_elements, elements


def write_report_fwd(params_fwd):
    """Create a PDF summary report for a completed forward-model run.

    Parameters
    ----------
    params_fwd : drama.io.cfg.ConfigFile
        Forward-model configuration containing run metadata and output paths.

    Returns
    -------
    None
        The PDF report is written to the configured run directory.

    The function reads available input and L1 product files and assembles them
    with configuration details into a processing report. NRCS and Doppler are
    read from the noisy ``L1b`` products. The Bragg and wave-breaking NRCS
    components are plotted when the intermediate file exists.

    In wave mode (``mode = WM``) the scene, intermediate and L1b fields are not
    plotted; the report holds the SAR spectra and the configuration tables. For the
    ``wv_mode_ifremer`` reader the spectra pages show the WW3 spectrum and the S1
    ICSM of up to 4 imagettes per WV swath.
    """
    
    # Note: this is unneccessary if you are also running the inversion, as it will have all the same information
    
    print('Generating processing report...')
    
    tnowshort       = datetime.now().strftime("%Y%m%dT%H%M")
    tnowlong        = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    # commit_hash     = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"]).strip().decode()

        
    # Attributes
    dau             = getattr(params_fwd,'dau')
    run_name        = getattr(params_fwd,'run_name')
    scenario        = getattr(params_fwd,'scenario')
    spec_run        = getattr(params_fwd,'spec_run')
    ascending       = getattr(params_fwd,'ascending',True)
    
    # Paths
    run_dir         = getattr(params_fwd,'run_dir')
    output_pdf      = os.path.join(run_dir,f'swb_report_fwd_{tnowshort}.pdf')
    pattern         = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    
    # Intermediate
    int_file        = f'intermediate_vars_nonoise_{pattern}.nc'
    int_path        = os.path.join(run_dir,'intermediate',int_file)
    
    # Level 1
    nrcs_file       = f'COV_{pattern}.nc'
    dop_file        = f'GDC_{pattern}.nc'
    imacs_file      = f'MACS_{pattern}.nc'
    cutoff_file     = f'cut_off_{pattern}.nc'
    icsm_file       = f'ICSM_{pattern}.nc'

    # === Set up PDF document ===
    doc         = SimpleDocTemplate(output_pdf, pagesize=A4, leftMargin=1*cm,rightMargin=1*cm,topMargin=1.5*cm,bottomMargin=1*cm)
    styles      = getSampleStyleSheet()
    elements    = []

    # === Header ===
    elements.append(Spacer(1, 10))
    elements.append(Paragraph("Harmony SWB Report", styles["Title"]))
    elements.append(Paragraph(f'Run name: {run_name}', styles["BodyText"]))
    elements.append(Paragraph(f'Created on {tnowlong}', styles["BodyText"]))
    # elements.append(Paragraph(f'SWB version: {commit_hash}', styles["BodyText"]))
    elements.append(Spacer(1, 10))


    # In wave mode (WM) only the SAR spectra and the configuration are reported:
    # no wind, current, intermediate or L1b fields.
    wave_mode       = getattr(params_fwd,'mode') == 'WM'

    # Sparse wave mode scene: map of the simulated imagettes on the first page; the
    # WW3 spectrum and ICSM of up to 4 imagettes per WV swath follow below
    wv_pages        = []
    if wave_mode and getattr(params_fwd,'model_reader') == 'wv_mode_ifremer' and 'ICSM' in getattr(params_fwd,'l1_variables'):
        wv_map, wv_pages = _wv_vignette_pages(params_fwd, os.path.join(run_dir,'L1c',icsm_file), doc, styles)
        elements.extend(wv_map)

    if not wave_mode:
        # === Read data ===
    
        # Input scene
        if os.path.isfile(os.path.join(run_dir,'input_scene','input_scene.nc')):
            modelData           = xr.open_dataset(os.path.join(run_dir,'input_scene','input_scene.nc'))
            modelData['dir0']   = np.arctan2(modelData['wnd_v'], modelData['wnd_u'])
            modelData['norm0']  = np.sqrt(modelData['wnd_v']**2 + modelData['wnd_u']**2)
            rot_angle           = -modelData['phi_r']
        
        else:
            model, _  = scene_tools.read_scene(params_fwd)
            modelData = xr.Dataset(
                data_vars=dict(
                    wnd_u       = (["az", "grg"], model['wnd_u']),
                    wnd_v       = (["az", "grg"], model['wnd_v']),
                    wnd_norm    = (["az", "grg"], model['wnd_norm']),
                    wnd_dir     = (["az", "grg"], model['wnd_dir']),
                    tsc_u       = (["az", "grg"], model['tsc_u']),
                    tsc_v       = (["az", "grg"], model['tsc_v']),
                    tsc_dir     = (['az','grg'], np.arctan2(model['tsc_v'], model['tsc_u'])),
                ),
                coords=dict(
                    longitude   = (["az", "grg"], model['longitude']),
                    latitude    = (["az", "grg"], model['latitude'])
                ),
                attrs=dict(
                    dx          = model['dx'],
                    dy          = model['dy'],
                )
            )
            if 'wave_breaking' in model.keys():
                modelData = modelData.assign(dict(q = (["az", "grg"], model['wave_breaking'])))
            if 'depth' in model.keys():
                modelData = modelData.assign(dict(depth = (["az", "grg"], model['depth'])))
            
            if getattr(params_fwd,'model_reader') != 'swath':
                model['rot_angle'] = np.radians(model['rot_angle'])
            
            rot_angle = model['rot_angle']

        # === Input scene ===
        # Title
        elements.append(Paragraph("<b>U10s and TSC</b>", styles["Heading2"]))
        elements.append(Spacer(1, 5))

        # Spatial extent of plots
        lat_range   = [modelData.latitude.values.min(),  modelData.latitude.values.max()]
        lon_range   = [modelData.longitude.values.min(), modelData.longitude.values.max()]
    
        grg_range   = [modelData.grg.values.min(),  modelData.grg.values.max()]
        az_range    = [modelData.az.values.min(), modelData.az.values.max()]
    
        ratio       = (az_range[1] - az_range[0])/(grg_range[1] - grg_range[0])
        figsize     = (4, 4*ratio)
        width       = np.round(doc.width*0.45).astype(int)

        # --- U10s ---
        u10s                = np.stack([modelData.wnd_u, modelData.wnd_v], axis=-1)
        u10s                = gplt.rot_vect(u10s, northing_rad=-np.radians(90)+np.mean(rot_angle))
        modelData["u10s"]   = (['az', 'grg'], np.linalg.norm(u10s, axis=-1))

        wnd_model_fig = gplt.geoquiver(modelData, u10s, decim=11, basedata=modelData, bvarname='u10s', sat='S1', figsize=figsize, 
            vmin=0, vmax=0.01, cmap="gray_r", bmin=0, bmax=15, bcmap='cividis', alpha=0.5, scale=300, widths=1, ascending=ascending,
            txt='U10s input scene (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)

        wnd_model_i = add_fig_to_pdf(wnd_model_fig, max_width=width)

        
        # --- TSC ---
        tsc = np.stack([modelData['tsc_u'], modelData['tsc_v']], axis=-1)
        tsc = gplt.rot_vect(tsc, northing_rad=-np.radians(90)+np.mean(rot_angle))
        modelData["tsc_norm"] = (['az', 'grg'], np.linalg.norm(tsc, axis=-1))

        tsc_model_fig = gplt.geoquiver(modelData, tsc, decim=11, basedata=modelData, bvarname='tsc_norm', sat='S1', figsize=figsize, 
            vmin=0, vmax=0.01, cmap="gray", bmin=0, bmax=1.2, bcmap='plasma', alpha=0.5, scale=10, widths=1, ascending=ascending,
            txt='Input scene TSC (m/s)', db=False,lon_range=lon_range, lat_range=lat_range, cblabelcolor='black', base_is_same=True)

        tsc_model_i = add_fig_to_pdf(tsc_model_fig, max_width=width)

        # Create a single row table for tsc images
        data = [[wnd_model_i, tsc_model_i]]
    
        table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(Spacer(1, 5))
        elements.append(table)
    
        # Table
        wind_mean_sim = np.nanmean(modelData["u10s"].values)
        tsc_mean_sim = np.nanmean(modelData["tsc_norm"].values)
        print(f'Mean U10s sim: {wind_mean_sim:.3f} m/s')
        print(f'Mean TSC sim:   {tsc_mean_sim:.3f} m/s')
               
        data_table = [
            ["Parameter", "Value"],
            ["Mean U10s sim", f"{wind_mean_sim:.3f}"],
            ["Mean TSC sim", f"{tsc_mean_sim:.3f}"],
        ]
    
        table = Table(data_table)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        elements.append(table)
    
    
    
        # === Fwd Model ===
        elements.append(PageBreak())
        elements.append(Paragraph("Forward model", styles['Heading1']))
    
        int_data = xr.open_dataset(int_path)
        int_data['fetch'] = int_data['fetch']/1e3 
    
        # k_p
        kp      = gplt.geoplot(int_data, "k_p", cmap='viridis', vmin=0, vmax=0.3, ascending=ascending, figsize=figsize, db=False, txt=["kp (rad/m)"],cblabelcolor='black')
    
        # Fetch
        fetch   = gplt.geoplot(int_data, "fetch", cmap='plasma', vmin=0, vmax=1e3, ascending=ascending, figsize=figsize, db=False, txt=["Fetch (km)"],cblabelcolor='black')
    
        # Wave-breaking
        q       = gplt.geoplot(int_data, "q", cmap='magma', vmin=0, vmax=0.1, ascending=ascending, figsize=figsize, db=False, txt=["q"],cblabelcolor='black')
    
        # Significant wave height
        hs      = gplt.geoplot(int_data, "Hs", cmap='viridis', vmin=0, vmax=4, ascending=ascending, figsize=figsize, db=False, txt=["Hs (m)"], cblabelcolor='black')
    
        width   = np.round(doc.width*0.32).astype(int)
        kp_i    = add_fig_to_pdf(kp, max_width=width)
        fetch_i = add_fig_to_pdf(fetch, max_width=width)
        q_i     = add_fig_to_pdf(q, max_width=width)
        hs_i    = add_fig_to_pdf(hs, max_width=width)
    
        # Create a table for images
        data = [[fetch_i, kp_i],[q_i, hs_i]]
        table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)

        # === L1 Data ===
        elements.append(PageBreak())
        elements.append(Paragraph("L1 data", styles['Heading1']))
    
        if 'COV' in getattr(params_fwd,'l1_variables'):
            elements.append(Paragraph("NRCS", styles['Heading2']))
    
            nrcs_path   = os.path.join(run_dir,'L1b',nrcs_file)
            # nrcs_path   = os.path.join(run_dir,'intermediate',nrcs_file)
            nrcsData    = xr.open_dataset(nrcs_path)
    
            # Backscatter
            nrcsHAm     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HA', pol='m', ascending=ascending, vmin=-35, vmax=-25, figsize=figsize, db=True, txt=["NRCS (dB)", "HA (m)"],cblabelcolor='black')
            nrcsS1m     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='S1', pol='m', ascending=ascending, vmin=-35, vmax=-25, figsize=figsize, db=True, txt=["NRCS (dB)", "S1 (H)"],cblabelcolor='black')
            nrcsHBm     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HB', pol='m', ascending=ascending, vmin=-35, vmax=-25, figsize=figsize, db=True, txt=["NRCS (dB)", "HB (m)"],cblabelcolor='black')
            nrcsHAM     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HA', pol='M', ascending=ascending, vmin=-20, vmax=-10, figsize=figsize, db=True, txt=["NRCS (dB)", "HA (M)"],cblabelcolor='black')
            nrcsS1M     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='S1', pol='M', ascending=ascending, vmin=-20, vmax=-10, figsize=figsize, db=True, txt=["NRCS (dB)", "S1 (V)"],cblabelcolor='black')
            nrcsHBM     = gplt.geoplot(nrcsData, "nrcs", cmap='gray', sat='HB', pol='M', ascending=ascending, vmin=-20, vmax=-10, figsize=figsize, db=True, txt=["NRCS (dB)", "HB (M)"],cblabelcolor='black')

            width = np.round(doc.width*0.32).astype(int)
            nrcsHAm_i = add_fig_to_pdf(nrcsHAm, max_width=width)
            nrcsS1m_i = add_fig_to_pdf(nrcsS1m, max_width=width)
            nrcsHBm_i = add_fig_to_pdf(nrcsHBm, max_width=width)
            nrcsHAM_i = add_fig_to_pdf(nrcsHAM, max_width=width)
            nrcsS1M_i = add_fig_to_pdf(nrcsS1M, max_width=width)
            nrcsHBM_i = add_fig_to_pdf(nrcsHBM, max_width=width)

            # Create a two row table for nrcs images
            data = [[nrcsHAm_i, nrcsS1m_i, nrcsHBm_i],[nrcsHAM_i, nrcsS1M_i, nrcsHBM_i]]
            table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
            table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
                ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ]))
            elements.append(table)

        # Intermediate
        int_file        = f'intermediate_vars_nonoise_{pattern}.nc'
        int_path        = os.path.join(run_dir,'intermediate',int_file)
    
        if os.path.isfile(int_path):
            elements.append(PageBreak())
            elements.append(Paragraph("NRCS components", styles["Heading2"]))
        
            int_data    = xr.open_dataset(int_path)
    
            # Bragg scattering
            braggS1     = gplt.geoplot(int_data, "nrcs_bragg_me", cmap='gray', sat='S1', ascending=ascending, vmin=-25, vmax=-10, figsize=figsize, db=True, txt=["NRCS Bragg (dB)", "S1 (VV)"],cblabelcolor='black')
            braggHA     = gplt.geoplot(int_data, "nrcs_bragg", cmap='gray', sat='HA', pol='M', ascending=ascending, vmin=-25, vmax=-10, figsize=figsize, db=True, txt=["NRCS Bragg (dB)", "HA (VM)"],cblabelcolor='black')
            braggHB     = gplt.geoplot(int_data, "nrcs_bragg", cmap='gray', sat='HB', pol='M', ascending=ascending, vmin=-25, vmax=-10, figsize=figsize, db=True, txt=["NRCS Bragg (dB)", "HB (VM)"],cblabelcolor='black')
        
            # Specular scattering (wave-breaking)
            wbS1        = gplt.geoplot(int_data, "nrcs_wb", cmap='gray', sat='HA', pol='M', ascending=ascending, vmin=-25, vmax=-15, figsize=figsize, db=True, txt=["NRCS spec (dB)", "S1 (VV)"],cblabelcolor='black')
            wbHA        = gplt.geoplot(int_data, "nrcs_wb", cmap='gray', sat='HA', pol='M', ascending=ascending, vmin=-25, vmax=-15, figsize=figsize, db=True, txt=["NRCS spec (dB)", "HA (VM)"],cblabelcolor='black')
            wbHB        = gplt.geoplot(int_data, "nrcs_wb", cmap='gray', sat='HB', pol='M', ascending=ascending, vmin=-25, vmax=-15, figsize=figsize, db=True, txt=["NRCS spec (dB)", "HB (VM)"],cblabelcolor='black')

            width       = np.round(doc.width*0.32).astype(int)
            braggHA_i   = add_fig_to_pdf(braggHA, max_width=width)
            braggS1_i   = add_fig_to_pdf(braggS1, max_width=width)
            braggHB_i   = add_fig_to_pdf(braggHB, max_width=width)
            wbHA_i      = add_fig_to_pdf(wbHA, max_width=width)
            wbS1_i      = add_fig_to_pdf(wbS1, max_width=width)
            wbHB_i      = add_fig_to_pdf(wbHB, max_width=width)
        
            # Create a two row table for nrcs images
            data = [[braggHA_i, braggS1_i, braggHB_i],[wbHA_i, wbS1_i, wbHB_i]]
            table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
            table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
                ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ]))
            elements.append(table)

        # Doppler
        if 'GDC' in getattr(params_fwd,'l1_variables'):
            elements.append(PageBreak())
            elements.append(Paragraph("Doppler", styles['Heading2']))
    
            dop_path    = os.path.join(run_dir,'L1b',dop_file)
            dopData     = xr.open_dataset(dop_path)
            dopHAm      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HA', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HA (m)"], cblabelcolor='black')
            dopS1m      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='S1', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "S1 (H)"], cblabelcolor='black')
            dopHBm      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HB', pol='m', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HB (m)"], cblabelcolor='black')
            dopHAM      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HA', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HA (M)"], cblabelcolor='black')
            dopS1M      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='S1', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "S1 (V)"], cblabelcolor='black')
            dopHBM      = gplt.geoplot(dopData, "dop", cmap='RdBu', sat='HB', pol='M', ascending=ascending, vmin=-40, vmax=40, figsize=figsize, db=False, txt=["Doppler (Hz)", "HB (M)"], cblabelcolor='black')

            width = np.round(doc.width*0.32).astype(int)
            dopHAm_i = add_fig_to_pdf(dopHAm, max_width=width)
            dopS1m_i = add_fig_to_pdf(dopS1m, max_width=width)
            dopHBm_i = add_fig_to_pdf(dopHBm, max_width=width)
            dopHAM_i = add_fig_to_pdf(dopHAM, max_width=width)
            dopS1M_i = add_fig_to_pdf(dopS1M, max_width=width)
            dopHBM_i = add_fig_to_pdf(dopHBM, max_width=width)

            # Create a two row table for dop images
            data = [[dopHAm_i, dopS1m_i, dopHBm_i],[dopHAM_i, dopS1M_i, dopHBM_i]]
            table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
            table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
                ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ]))
            elements.append(table)

        # IMACS
        if 'MACS' in getattr(params_fwd,'l1_variables') and getattr(params_fwd,'mode') == 'IWS':
            elements.append(PageBreak())
            elements.append(Paragraph("IMACS", styles['Heading2']))
    
            imacs_path = os.path.join(run_dir,'L1c',imacs_file)
            imacsData = xr.open_dataset(imacs_path)
            if 'macs' in imacsData.data_vars:
                imacsData = imacsData.assign({'imacs': (('az','grg','sat','pol'), imacsData.imacs.values['i'])})
            imacsHAM = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='HA', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "HA (M)"], cblabelcolor='black')
            imacsS1M = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='S1', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "S1 (V)"], cblabelcolor='black')
            imacsHBM = gplt.geoplot(imacsData, "imacs", cmap='RdBu', sat='HB', pol='M', ascending=ascending, vmin=-3e-6, vmax=3e-6, figsize=figsize, db=False, txt=["IMACS", "HB (M)"], cblabelcolor='black')

            imacsHAM_i = add_fig_to_pdf(imacsHAM, max_width=width)
            imacsS1M_i = add_fig_to_pdf(imacsS1M, max_width=width)
            imacsHBM_i = add_fig_to_pdf(imacsHBM, max_width=width)
    
            # Create a table
            data = [[imacsHAM_i, imacsS1M_i, imacsHBM_i]]
            table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
            table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
                ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ]))
            elements.append(table)

        #Cut-off
        if 'cutoff' in getattr(params_fwd,'l1_variables') and getattr(params_fwd,'mode') == 'IWS':
            elements.append(Paragraph("Azimuth cut-off", styles['Heading2']))
    
            cutoff_path = os.path.join(run_dir,'L1c',cutoff_file)
            cutoffData = xr.open_dataset(cutoff_path)
    
            if 'cutoff' in cutoffData:
                cutoffData = cutoffData.rename_vars({'cutoff':'cut_off'})
    
            cutoffHAM = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='HA', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "HA"], cblabelcolor='black')
            cutoffS1M = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='S1', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "S1"], cblabelcolor='black')
            cutoffHBM = gplt.geoplot(cutoffData, "cut_off", cmap='plasma', sat='HB', pol='M', ascending=ascending, vmin=50, vmax=250, figsize=figsize, db=False, txt=["Cut-off", "HB"], cblabelcolor='black')

            cutoffHAM_i = add_fig_to_pdf(cutoffHAM, max_width=width)
            cutoffS1M_i = add_fig_to_pdf(cutoffS1M, max_width=width)
            cutoffHBM_i = add_fig_to_pdf(cutoffHBM, max_width=width)
    
            # Create a table for cutoff images
            data = [[cutoffHAM_i, cutoffS1M_i, cutoffHBM_i]]
            table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
            table.setStyle(TableStyle([
                ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
                ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
                ('LEFTPADDING', (0,0), (-1,-1), 0),
                ('RIGHTPADDING', (0,0), (-1,-1), 0),
                ('TOPPADDING', (0,0), (-1,-1), 0),
                ('BOTTOMPADDING', (0,0), (-1,-1), 0),
            ]))
            elements.append(table)
    
    # SAR spectra
    if 'ICSM' in getattr(params_fwd,'l1_variables') and wave_mode and getattr(params_fwd,'model_reader') == 'wv_mode_ifremer':
        elements.extend(wv_pages)

    elif 'ICSM' in getattr(params_fwd,'l1_variables') and wave_mode:
        elements.append(PageBreak())
        elements.append(Paragraph("Cross-spectra (ICSM)", styles['Heading2']))

        width           = np.round(doc.width*0.32).astype(int)
        icsm_path       = os.path.join(run_dir,'L1c',icsm_file)
        icsmData        = xr.open_dataset(icsm_path).squeeze()
        
        kx_min          = icsmData.kx.min().values
        kx_max          = icsmData.kx.max().values
        ky_min          = icsmData.ky.min().values
        ky_max          = icsmData.ky.max().values
        
        xspecHAm        = np.abs(icsmData.crspec_r.sel(sat='HA',pol='m') + 1j*icsmData.crspec_i.sel(sat='HA',pol='m'))
        xspecS1m        = np.abs(icsmData.crspec_r.sel(sat='S1',pol='m') + 1j*icsmData.crspec_i.sel(sat='S1',pol='m'))
        xspecHBm        = np.abs(icsmData.crspec_r.sel(sat='HB',pol='m') + 1j*icsmData.crspec_i.sel(sat='HB',pol='m'))
        xspecHAM        = np.abs(icsmData.crspec_r.sel(sat='HA',pol='M') + 1j*icsmData.crspec_i.sel(sat='HA',pol='M'))
        xspecS1M        = np.abs(icsmData.crspec_r.sel(sat='S1',pol='M') + 1j*icsmData.crspec_i.sel(sat='S1',pol='M'))
        xspecHBM        = np.abs(icsmData.crspec_r.sel(sat='HB',pol='M') + 1j*icsmData.crspec_i.sel(sat='HB',pol='M'))
        
        xspecHAm_fig    = plt.figure(); plt.imshow(xspecHAm,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('HA, m'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
        xspecS1m_fig    = plt.figure(); plt.imshow(xspecS1m,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('S1, m'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
        xspecHBm_fig    = plt.figure(); plt.imshow(xspecHBm,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('HB, m'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
        xspecHAM_fig    = plt.figure(); plt.imshow(xspecHAM,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('HA, M'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
        xspecS1M_fig    = plt.figure(); plt.imshow(xspecS1M,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('S1, M'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
        xspecHBM_fig    = plt.figure(); plt.imshow(xspecHBM,extent=[kx_min,kx_max,ky_min,ky_max],origin='lower'); plt.title('HB, M'); plt.xlabel('k_x'); plt.ylabel('k_y'); plt.colorbar()
    
        xspecHAm_i      = add_fig_to_pdf(xspecHAm_fig, max_width=width)
        xspecS1m_i      = add_fig_to_pdf(xspecS1m_fig, max_width=width)
        xspecHBm_i      = add_fig_to_pdf(xspecHBm_fig, max_width=width)
        xspecHAM_i      = add_fig_to_pdf(xspecHAM_fig, max_width=width)
        xspecS1M_i      = add_fig_to_pdf(xspecS1M_fig, max_width=width)
        xspecHBM_i      = add_fig_to_pdf(xspecHBM_fig, max_width=width)
    
        # Create a two row table for spec images
        data = [[xspecHAm_i, xspecS1m_i, xspecHBm_i],[xspecHAM_i, xspecS1M_i, xspecHBM_i]]
        table = Table(data, colWidths=[width, width, width], hAlign='CENTER', spaceBefore=0, spaceAfter=0)  # same widths as max_width
        table.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'TOP'),   # align images to top
            ('ALIGN', (0,0), (-1,-1), 'CENTER'), # center images in cells
            ('LEFTPADDING', (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING', (0,0), (-1,-1), 0),
            ('BOTTOMPADDING', (0,0), (-1,-1), 0),
        ]))
        elements.append(table)
    
    # === Print forward model parameter file values ===
    elements.append(PageBreak())
    styles = getSampleStyleSheet()
    normal = styles["BodyText"]
    elements.append(Paragraph("Forward model parameters", styles['Heading2']))
    
    if getattr(params_fwd,'wind_is_u10s','True'):
        wind_type = 'U10s'
    else:
        wind_type = 'U10'
    
    if getattr(params_fwd,'model_reader') == 'swath':
        if getattr(params_fwd,'spec_file') is None:
            setattr(params_fwd,'spec_file','None')
        
        data_table = [
            ["Parameter", "Value"],
            [Paragraph("main_path", normal), Paragraph(getattr(params_fwd,'main_path'), normal)],
            [Paragraph("mission_config_file", normal), Paragraph(getattr(params_fwd,'mission_config_file'), normal)],
            [Paragraph("spec_file", normal), Paragraph(getattr(params_fwd,'spec_file'), normal)],
            [Paragraph("scene_file", normal), Paragraph(getattr(params_fwd,'scene_file'), normal)],
            [Paragraph("wind_type", normal), Paragraph(wind_type, normal)],
            [Paragraph("run_name", normal), Paragraph(getattr(params_fwd,'run_name'), normal)],
            [Paragraph("l1_variables", normal), Paragraph(f'{getattr(params_fwd,'l1_variables')}', normal)],
            [Paragraph("rx_ipc_name", normal), Paragraph(getattr(params_fwd,'rx_ipc_name'), normal)],
            [Paragraph("rx_cpc_name", normal), Paragraph(getattr(params_fwd,'rx_cpc_name'), normal)],
            [Paragraph("inc_near", normal), Paragraph(f'{getattr(params_fwd,'inc_near')}', normal)],
            [Paragraph("mode", normal), Paragraph(getattr(params_fwd,'mode'), normal)],
            [Paragraph("txpol", normal), Paragraph(getattr(params_fwd,'txpol'), normal)],
            [Paragraph("rxpolbase", normal), Paragraph(getattr(params_fwd,'rxpolbase'), normal)],
            [Paragraph("clock_err_bw", normal), Paragraph(f'{getattr(params_fwd,'clock_err_bw')}', normal)],
            [Paragraph("clock_err_power", normal), Paragraph(f'{getattr(params_fwd,'clock_err_power')}', normal)],
            [Paragraph("scenario", normal), Paragraph(getattr(params_fwd,'scenario'), normal)],
            [Paragraph("model_reader", normal), Paragraph(getattr(params_fwd,'model_reader'), normal)],
            [Paragraph("orbit_num", normal), Paragraph(f'{getattr(params_fwd,'orbit_num')}', normal)],
            [Paragraph("time", normal), Paragraph(f'{getattr(params_fwd,'time')}', normal)],
            [Paragraph("ascending", normal), Paragraph(f'{getattr(params_fwd,'ascending')}', normal)],
            [Paragraph("add_current_Doppler", normal), Paragraph(f'{getattr(params_fwd,'add_current_Doppler')}', normal)],
            [Paragraph("time", normal), Paragraph(f'{getattr(params_fwd,'time')}', normal)],
            [Paragraph("spec_run", normal), Paragraph(getattr(params_fwd,'spec_run'), normal)],
            [Paragraph("spec_model", normal), Paragraph(getattr(params_fwd,'spec_model'), normal)],
            [Paragraph("lambda_min", normal), Paragraph(f'{getattr(params_fwd,'lambda_min')}', normal)],
            [Paragraph("lambda_max", normal), Paragraph(f'{getattr(params_fwd,'lambda_max')}', normal)],
            [Paragraph("n_k", normal), Paragraph(f'{getattr(params_fwd,'n_k')}', normal)],
            [Paragraph("fetch", normal), Paragraph(f'{getattr(params_fwd,'fetch')}', normal)],
            [Paragraph("SAR_spectra_lambda_max", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_lambda_max')}', normal)],
            [Paragraph("spec_samp", normal), Paragraph(f'{getattr(params_fwd,'spec_samp')}', normal)],
            [Paragraph("SAR_spectra_looks", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_looks')}', normal)],
            [Paragraph("SAR_spectra_dT", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_dT',0.075)}', normal)],
            [Paragraph("SAR_spectra_noise", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_noise')}', normal)],
            [Paragraph("spec_type_doppler_backscatter", normal), Paragraph(getattr(params_fwd,'spec_type_doppler_backscatter'), normal)],
            [Paragraph("spec_type_imacs_cutoff", normal), Paragraph(getattr(params_fwd,'spec_type_imacs_cutoff'), normal)],
            [Paragraph("k_l", normal), Paragraph(f'{getattr(params_fwd,'k_l')}', normal)],
        ]

    else:
        data_table = [
            ["Parameter", "Value"],
            [Paragraph("main_path", normal), Paragraph(getattr(params_fwd,'main_path'), normal)],
            [Paragraph("mission_config_file", normal), Paragraph(getattr(params_fwd,'mission_config_file'), normal)],
            [Paragraph("spec_file", normal), Paragraph(getattr(params_fwd,'spec_file'), normal)],
            [Paragraph("scene_file", normal), Paragraph(getattr(params_fwd,'scene_file'), normal)],
            [Paragraph("run_name", normal), Paragraph(getattr(params_fwd,'run_name'), normal)],
            [Paragraph("wind_type", normal), Paragraph(wind_type, normal)],
            [Paragraph("l1_variables", normal), Paragraph(f'{getattr(params_fwd,'l1_variables')}', normal)],
            [Paragraph("rx_ipc_name", normal), Paragraph(getattr(params_fwd,'rx_ipc_name'), normal)],
            [Paragraph("rx_cpc_name", normal), Paragraph(getattr(params_fwd,'rx_cpc_name'), normal)],
            [Paragraph("inc_near", normal), Paragraph(f'{getattr(params_fwd,'inc_near')}', normal)],
            [Paragraph("mode", normal), Paragraph(getattr(params_fwd,'mode'), normal)],
            [Paragraph("txpol", normal), Paragraph(getattr(params_fwd,'txpol'), normal)],
            [Paragraph("rxpolbase", normal), Paragraph(getattr(params_fwd,'rxpolbase'), normal)],
            [Paragraph("clock_err_bw", normal), Paragraph(f'{getattr(params_fwd,'clock_err_bw')}', normal)],
            [Paragraph("clock_err_power", normal), Paragraph(f'{getattr(params_fwd,'clock_err_power')}', normal)],
            [Paragraph("scenario", normal), Paragraph(getattr(params_fwd,'scenario'), normal)],
            [Paragraph("model_reader", normal), Paragraph(getattr(params_fwd,'model_reader'), normal)],
            [Paragraph("rot_angle", normal), Paragraph(f'{getattr(params_fwd,'rot_angle')}', normal)],
            [Paragraph("sizeaz", normal), Paragraph(f'{getattr(params_fwd,'sizeaz')}', normal)],
            [Paragraph("sizer", normal), Paragraph(f'{getattr(params_fwd,'sizer')}', normal)],
            [Paragraph("add_current_Doppler", normal), Paragraph(f'{getattr(params_fwd,'add_current_Doppler')}', normal)],
            # [Paragraph("time", normal), Paragraph(f'{getattr(params_fwd,'time')}', normal)],
            [Paragraph("spec_run", normal), Paragraph(getattr(params_fwd,'spec_run'), normal)],
            [Paragraph("spec_model", normal), Paragraph(getattr(params_fwd,'spec_model'), normal)],
            [Paragraph("lambda_min", normal), Paragraph(f'{getattr(params_fwd,'lambda_min')}', normal)],
            [Paragraph("lambda_max", normal), Paragraph(f'{getattr(params_fwd,'lambda_max')}', normal)],
            [Paragraph("n_k", normal), Paragraph(f'{getattr(params_fwd,'n_k')}', normal)],
            [Paragraph("fetch", normal), Paragraph(f'{getattr(params_fwd,'fetch')}', normal)],
            [Paragraph("SAR_spectra_lambda_max", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_lambda_max')}', normal)],
            [Paragraph("spec_samp", normal), Paragraph(f'{getattr(params_fwd,'spec_samp')}', normal)],
            [Paragraph("SAR_spectra_looks", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_looks')}', normal)],
            [Paragraph("SAR_spectra_dT", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_dT',0.075)}', normal)],
            [Paragraph("SAR_spectra_noise", normal), Paragraph(f'{getattr(params_fwd,'SAR_spectra_noise')}', normal)],
            # [Paragraph("swell", normal), Paragraph(f'{getattr(params_fwd,'swell')}', normal)],
            [Paragraph("spec_type_doppler_backscatter", normal), Paragraph(getattr(params_fwd,'spec_type_doppler_backscatter'), normal)],
            [Paragraph("spec_type_imacs_cutoff", normal), Paragraph(getattr(params_fwd,'spec_type_imacs_cutoff'), normal)],
            [Paragraph("k_l", normal), Paragraph(f'{getattr(params_fwd,'k_l')}', normal)],
        ]
        if getattr(params_fwd,'model_reader') == 'wv_mode_ifremer':
            # The day, pass direction and polarization select the imagettes of the run
            row = 1 + next(i for i, r in enumerate(data_table) if i and r[0].text == "model_reader")
            data_table.insert(row, [Paragraph("time", normal), Paragraph(f'{getattr(params_fwd,'time')}', normal)])
            data_table.insert(row + 1, [Paragraph("ascending", normal), Paragraph(f'{getattr(params_fwd,'ascending')}', normal)])
    table = Table(data_table,colWidths=[0.35*doc.width, 0.65*doc.width])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
    ]))
    elements.append(table)

    elements.append(PageBreak())
    elements.append(Paragraph("Mission configuration parameters", styles["Heading2"]))
    elements.append(_mission_config_table(
        getattr(params_fwd, 'mission_config_file'), params_fwd, doc, styles
    ))


    # === Build PDF ===
    doc.build(elements)
    print(f"PDF report created: {output_pdf}")


def add_fig_to_pdf(fig, max_width=200, max_height=500, dpi=150, left=0.01, adjust=True):
    """
    Convert a Matplotlib figure to a ReportLab Image that fits inside
    max_width x max_height points, preserving the figure's aspect ratio.
    With ``adjust=False`` the figure keeps its own layout.
    """
    # Save figure to in-memory buffer
    buf = io.BytesIO()
    if adjust:
        fig.subplots_adjust(
            left=left,
            right=0.8,  # space for colorbar / labels
            bottom=0.1, # space for x-axis ticks
            top=0.95     # space for title / top labels
        )
    if fig.axes and hasattr(fig.axes[0], 'gridlines'):
        map_axis = fig.axes[0]
        _, y0, _, axis_height = map_axis.get_position().bounds
        map_axis.set_position([0.08, y0, 0.78, axis_height])
    fig.savefig(buf, format='png', dpi=dpi, pad_inches=0.05)
    plt.close(fig)
    buf.seek(0)

    # Get figure size in inches
    w_in, h_in = fig.get_size_inches()
    pt_per_inch = 72  # ReportLab uses points
    fig_width_pt = w_in * pt_per_inch
    fig_height_pt = h_in * pt_per_inch

    # Compute aspect ratio
    aspect = fig_height_pt / fig_width_pt

    # Scale proportionally
    width = min(fig_width_pt, max_width)
    height = width * aspect

    if height > max_height:
        height = max_height
        width = height / aspect

    # Create ReportLab Image
    img = Image(buf, width=width, height=height)
    return img

