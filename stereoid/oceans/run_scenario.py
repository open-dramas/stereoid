# Harmony Ocean Scientific Workbench
# Contains modules needed to run rowrd model, inversion and LUT generation

import os
import numpy as np
import xarray as xr
from drama.io import cfg as cfg
from datetime import datetime

from stereoid.oceans.forward_models.RIM_constants import constants as co
import stereoid.utils.tools as tools
import stereoid.oceans.scene_preparation.scene_tools as scene_tools
import stereoid.oceans.forward_models.spectrum_tools as spectrum_tools
import stereoid.oceans.forward_models.backscatter_doppler_tools as bkscatter_doppler
import stereoid.oceans.inversion.retrieval_tools as retrieval_tools
import stereoid.oceans.tools.observation_tools as obs_tools
import stereoid.oceans.io.read_tools as read_tools
import stereoid.oceans.io.write_tools as write_tools
import stereoid.oceans.postprocessing as postprocessing
import stereoid.oceans.forward_models.lut_tools as lut_tools
import stereoid.oceans.forward_models.spectrum_tools as spec_tools
import stereoid.oceans.visualization.wave_spectra_plot as wsplt


def run_stereoid_fwd(fwd_config_path, overrides=None):
    """Run the configured forward model and write the requested L1 products.

    Parameters
    ----------
    fwd_config_path : str or os.PathLike
        Path to the forward-model configuration file.
    overrides : dict, optional
        Configuration attributes to replace after loading the file, commonly
        used by batch-processing workflows.

    Returns
    -------
    None
        Results are written to the configured run directory.

    The routine prepares geometry, scene and wave spectra, computes requested
    backscatter/Doppler and SAR-spectrum products, and optionally adds noise
    and writes a processing report. An existing noise-free intermediate file is
    reused, and the L1c step is skipped when every requested L1c product
    already exists in the run directory.
    """
    
    # -- Read parameter config file
    par         = read_fwd_config(fwd_config_path)
    
    # -- Check for parameter overrides (for modifying params in batch scripts)
    if overrides is not None:
        for key, value in overrides.items():
            setattr(par, key, value)
            print(f'Overriding config option {key}: {value}')
            
            if key == 'run_name':
                run_dir = os.path.join(getattr(par,'main_path'),'RESULTS',value)
                setattr(par,'run_dir',run_dir)
    
    # Save some params that are used a lot
    run_dir     = getattr(par,'run_dir')
    dau         = getattr(par,'dau')
    inc_near    = np.deg2rad(getattr(par,'inc_near'))
    lambda_min  = getattr(par,'lambda_min')
    lambda_max  = getattr(par,'lambda_max')
    n_k         = getattr(par,'n_k')
    f0          = getattr(par,'f0')
    k0          = 2 * np.pi * f0 / co.c

    if not os.path.exists(run_dir):
        os.makedirs(run_dir)

    # -- Observation geometry
    print("Build observation and geometry")
    obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), inc_near, dau=dau, ascending=getattr(par,'ascending',True))

    # -- Radar performance model
    fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)   
    
    # -- Read model data
    print("Read model data.")
    model, _ = scene_tools.read_scene(par)
    model_shape = model["wnd_norm"].shape
    
    # -- Read wave spectra
    print("Read wave spectra.")
    if getattr(par,'spec_model') == 'SWAN':
        sizeaz      = getattr(par,'sizeaz')
        sizer       = getattr(par,'sizer')
        rot_angle   = getattr(par,'rot_angle')
        
        if getattr(par,'read_from_netcdf',False):
            swan_nc_file = scene_tools.construct_swan_filepath(getattr(par,'spec_file'), getattr(par,'swan_dir'), sizeaz, sizer)
            print(f"Read SWAN spectra from netCDF file at {swan_nc_file}")
            ws = xr.open_dataset(swan_nc_file)
            
            import matplotlib.pyplot as plt
            plt.imshow(ws.efth.isel(station=1,time=0).values)
        else:
            print(f"Read SWAN spectra from {getattr(par,'spec_file')}")
            ws = scene_tools.read_swan_spectra(getattr(par,'spec_file'), sizeaz, sizer,getattr(par,'swan_as_nc',True), rot_angle)
            ind = np.isnan(ws['efth'][0, :, 0, 0].values)
            ws['efth'][0, ind, :, :] = ws['efth'][0, 0, :, :]
            # find the index of the first element that is not nan
            not_nan_index = (~ind).nonzero()[0][0]
            # nonzero returns a tuple of an array so index twice
            ws['efth'][0, ind, :, :] = ws['efth'][0, not_nan_index, :, :]

    elif getattr(par,'spec_model') == 'WW3': 
        print(f"Reading WWIII long-wave spectra from {getattr(par,'spec_file')}")
        ws = xr.open_dataset(getattr(par,'spec_file'))
    
        # Select time
        if 'time' in ws.coords and ws.time.size > 1:
            time = datetime.strptime(getattr(par,'time'),'%Y-%m-%dT%H:%M')
            ws = ws.sel(time=time).squeeze()
    
        # Change order of dimensions to match those of SWAN.
        if 'lat' in ws.dims and 'lon' in ws.dims:
            ws = ws.transpose("lat", "lon", "freq", "dir")
        elif 'lat' in ws.coords and 'lon' in ws.coords:
            ws = ws.transpose("station", "freq", "dir")

        # Sparse scene: keep only the stations used by this scene
        if 'ws_station' in model:
            ws = ws.sel(station=np.unique(model['ws_station'][model['ws_station'] >= 0]))

        # Convert the spectrum from m^2 Hz^-1 rad^-1 to m^2 Hz^-1 degree^-1
        ws["efth"] = ws.efth * np.pi / 180

        # Convert from the oceanographic convention to the nautical to
        # match our saved SWAN data.
        ws = ws.assign_coords({"dir": (ws.dir + 180) % 360})
        ws = ws.sortby("dir")
        
        # Apply rotation angle to wave spectrum
        if getattr(par,'model_reader') == 'swath':
            # Rotation is approximately constant in azimuth, only varies a little in range
            rot_angle = np.nanmean(model['rot_angle'] * 180/np.pi)
        elif 'ws_station' in model:
            # Sparse scene: each cell's spectrum is rotated by its own model['rot_angle']
            # in the spectrum tools
            rot_angle = 0.0
        else:
            rot_angle = getattr(par,'rot_angle')

        ws = ws.assign_coords({"dir": (ws.dir - rot_angle) % 360})
        ws = ws.sortby("dir")
        
    else:
        ws = None   

    # adjust observation geometry to match the width of model's swath
    shp1 = model_shape[1]
    _spac = np.arange(shp1).reshape((1, shp1)) * model["dx"]
    
    # set_swath modifies the properties of obs_geo
    obs_geo.concordia.set_swath(inc_near, _spac)
    obs_geo.discordia.set_swath(inc_near, _spac)
    obs_geo.sentinel1.set_swath(inc_near, _spac)
    
    # Inititalize wavenumber grids
    wn = spec_tools.wave_number_grids_polar(lambda_min, lambda_max, n_k)
    
    # -- Bistatic backscatter, covariances and Doppler
    if any(item in getattr(par,'l1_variables') for item in ("COV", "GDC")): 
        
        # Check if a result already exists
        run_dir  = getattr(par,'run_dir')
        scenario = getattr(par,'scenario')
        spec_run = getattr(par,'spec_run')
        run_name = getattr(par,'run_name')
        int_file = os.path.join(run_dir,'intermediate',f'intermediate_vars_nonoise_{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}.nc')
        
        if os.path.isfile(int_file):
            print('Intermediate result file found.')
            l1b_sim = xr.open_dataset(int_file)
            setattr(par, 'save_intermediate_vars', False)
        else:
            print("Simulating backscatter and Doppler (L1b)")
            l1b_sim = bkscatter_doppler.backscatter_doppler(
                ws,
                model,
                obs_geo, 
                wn,
                None, # Pre-assigned fetch is for LUT generation
                par,
            )
            
            # Save noise-free L1b data
            write_tools.save_l1b(l1b_sim, par, noise=0)
    
        if getattr(par,'noise') is True:
            dgeom = {
                "obs_geo": obs_geo,
                "fstr_dual": fstr_dual,
                "fstr_ati": fstr_ati,
                "fstr_s1": fstr_s1,
            }

            # Simulate system noise
            l1b_noisy = bkscatter_doppler.add_noise(l1b_sim, par, dic_geom=dgeom) 
            
            # Save noisy L1b data
            write_tools.save_l1b(l1b_noisy, par, noise=1)
    
    
    # -- SAR co-spectra, cross-spectra imacs and cutoff
    # Check which requested L1c products already exist
    run_dir  = getattr(par,'run_dir')
    scenario = getattr(par,'scenario')
    spec_run = getattr(par,'spec_run')
    run_name = getattr(par,'run_name')
    pattern  = f'{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}'
    l1c_files = {
        'ICSM':   os.path.join(run_dir,'L1c',f'ICSM_{pattern}.nc'),
        'MACS':   os.path.join(run_dir,'L1c',f'MACS_{pattern}.nc'),
        'cutoff': os.path.join(run_dir,'L1c',f'cut_off_{pattern}.nc'),
    }
    l1c_requested = [v for v in l1c_files if v in getattr(par,'l1_variables')]
    l1c_missing   = [v for v in l1c_requested if not os.path.isfile(l1c_files[v])]

    if l1c_requested and not l1c_missing:
        print(f"L1c products {l1c_requested} found.")
    elif l1c_missing:
        print("Simulating SAR co-spectra, cross-spectra, MACS and cut-off (L1c)")
        l1c_out = spectrum_tools.make_SAR_spectra(
            ws,
            model,
            obs_geo,
            wn,
            par,
            k_r=k0,
            progress_bar=True,
            fetch=0.0
        )

        # Sparse scene: one cell per station (spec_samp = [1, 1])
        if 'ws_station' in model:
            l1c_out = l1c_out.assign_coords(station=(('az', 'grg'), model['ws_station']))
            l1c_out['station'].attrs = {'long_name': 'station index in spec_file, -1 if empty'}

        # Save L1c data
        write_tools.save_l1c(l1c_out,par)

    # Save fwd cfg file
    # Useful for running the inversion
    write_tools.save_config(par)
        
    # Save report
    if getattr(par,'save_report'):
        postprocessing.write_report_fwd(par)
    
    



def compute_lut(lut_cfg_path):
    """Runs the harmony/stereoid forward model with a simplified
    spectral parameterization over a user-specified range of
    incidence angles, wind speeds and inverse wave ages to create
    a look-up table used in the inversion for L2 product generation.
    Calls worker_lut() to compute LUT result for one set of inputs, in a
    multiprocessing pool of nprocessor workers. The orbit direction follows
    the 'ascending' setting (default True) and is stored in the LUT attributes.
    -----------
    Parameters:
    lut_cfg_path: string
        Path to lut configuration file containing settings for 
        the lut generation run.

    Returns:
    None
    """

    # Read cfg file
    par = read_lut_cfg(lut_cfg_path)

    # Read params
    date    = getattr(par,'date')
    dau     = int(getattr(par,'dau')/1e3)
    res_dir = getattr(par,'res_dir')

    if not os.path.exists(res_dir):
            os.makedirs(res_dir)

    # Observation geometry
    inc_near = np.deg2rad(getattr(par,'inc_near'))
    obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), inc_near, dau=getattr(par,'dau'), ascending=getattr(par,'ascending',True))

    # set_swath modifies the properties of obs_geo
    range_length, nb_points = getattr(par,'lut_incidence_range')
    nb_points = int(nb_points)
    _spac = np.linspace(0, range_length,num=nb_points).reshape((1, nb_points))
    obs_geo.concordia.set_swath(inc_near, _spac)
    obs_geo.discordia.set_swath(inc_near, _spac)
    obs_geo.sentinel1.set_swath(inc_near, _spac)

    # Set up parameter sweep
    lut_iwa_range   = getattr(par,'lut_iwa_range')
    lut_wind_range  = getattr(par,'lut_wind_range')
    iwa_sweep       = np.arange(lut_iwa_range[0], lut_iwa_range[1], lut_iwa_range[2])
    wind_sweep      = tools.arange_phil(lut_wind_range[0], lut_wind_range[1], lut_wind_range[2])

    print('iwa sweep: ', iwa_sweep)
    print('wnd sweep: ', wind_sweep)

    # Prepare jobs
    print("Prepare jobs")
    list_key_param = [
        "lambda_min", 
        "lambda_max", 
        "n_k", 
        "txpol", 
        "rxpolbase",
        "progress_bar", 
        "res_dir", 
        "spec_samp", 
        "l1_variables",
        "SAR_spectra_lambda_max", 
        "SAR_spectra_looks", 
        "k_l"]
    
    from_param = {}
    for key in list_key_param:
        from_param[key] = getattr(par, key)
    
    jobs = []
    for _wnd in wind_sweep:
        for _iwa in iwa_sweep:
            job = (_wnd, _iwa, nb_points, par, obs_geo)
            jobs.append(job)
            
    num_jobs = len(jobs)

    print(f'{num_jobs} jobs')

    # Set up multiprocessing pool
    import multiprocessing
    THREADS = getattr(par,'nprocessor')
    pool = multiprocessing.Pool(THREADS)
    pool.map(worker_lut, jobs)
    pool.close()
    
    # For debugging locally 
    # Comment calls to pool to use
    # num_done = 0
    # for _job in jobs:
    #     worker_lut(_job)
    #     num_done = num_done + 1
    #     print('Done ' + str(num_done) + ' of ' + str(num_jobs))
    
    # Aggregate the output files
    write_tools.aggregate_luts(['nrcs','gdc','macs','cutoff'], res_dir, date, dau)


def worker_lut(*args):
    """Called by compute_lut() : This is essentially a simplified version of the forward model, 
    designed to run with an Elfouhaily spectrum and a set wind speed, iwa, etc. Each result of one of these
    runs is tabulated within the LUT. 
    -----------
    Parameters:
    _wnd_norm: float
        Wind speed norm in m/s.
    _iwa: float
        Inverse wave age
    nb_points: int
        Number of points in incidence angle range
    par: cfg object
        Configuration file object containing user-defined settings
    obs_geo: ObsGeoTrio class
        Class containing geometry of harmony and sentinel-1 orbits

    Returns:
    None
    """
     
    _wnd_norm, _iwa, nb_points, par, obs_geo = args[0]

    # Read params
    dau             = getattr(par,'dau')
    res_dir         = getattr(par,'res_dir')
    lambda_min      = getattr(par,'lambda_min')
    lambda_max      = getattr(par,'lambda_max')
    n_k             = getattr(par,'n_k')
    l1_variables    = getattr(par,'l1_variables')

    # Ensure the following params are set
    setattr(par,'spec_type_doppler_backscatter','LUT')
    setattr(par,'spec_type_imacs_cutoff','LUT')
    setattr(par,'progress_bar',False)

    # File naming pattern
    date        = getattr(par,'date')
    daun        = int(np.round(dau/1000))
    iwn         = int(np.round(_wnd_norm*10))
    wan         = int(np.round(_iwa*100))
    pattern     = f'lut_{date}_companion{daun:03d}km_wind_{iwn:02d}_iwa_{wan:03d}'
    out_path    = os.path.join(res_dir,pattern)

    # Compute fetch from iwa
    X_0     = 22E3 # dimensionless fetch scalar
    g       = co.g
    X       = np.arctanh((_iwa / 0.84) ** (-1/0.75)) ** (1 / 0.4) * X_0
    k_0     = g / _wnd_norm ** 2
    fetch   = X / k_0
    ws      = None

    # model dict should contain wnd_u, wnd_v, wnd_norm, wnd_anomaly
    model = scene_tools.generate_wind(nb_points, _wnd_norm)

    # Spectrum for short waves
    wn = spec_tools.wave_number_grids_polar(lambda_min, lambda_max, n_k)
    
    # Add some dummy coordinates
    model['az']     = np.arange(1,model['wnd_norm'].shape[0]+1)
    model['grg']    = np.arange(1,model['wnd_norm'].shape[1]+1)
    model['lat'], model['lon'] = np.meshgrid(model['grg'], model['az'])
    model['phi_r']  = np.zeros_like(model['lat'])

    # Polarimetric bistatic backscatter and Doppler
    if 'l1b' in l1_variables:
        print("Polarimetric backscatter and Doppler")
        lut = bkscatter_doppler.backscatter_doppler(
            ws,
            model,
            obs_geo, 
            wn,
            fetch,
            par,
        )
        
        # Fix coordinates to match LUT        
        lut = lut.assign_coords({'iwa': _iwa})
        lut = lut.assign_coords({'wnd_dir': ('az', model['wnd_dir'][:,0])})
        lut = lut.swap_dims({'az':'wnd_dir'})
        lut = lut.drop_vars('az')
        lut['inc'] = lut['inc'].sel(sat='S1').squeeze()
        lut = lut.swap_dims({'grg':'inc'})
        lut = lut.drop_vars('grg')
        if 'bist_ang' in lut:
            lut = lut.drop_vars('bist_ang')
        if 'phi_s_me' in lut:
            lut = lut.drop_vars('phi_s_me')
        
        # Save output
        write_tools.save_lut(lut, out_path, ["NRCS", "GDC"], par)
    
    # Compute IMACS and cut-off
    if 'l1c' in l1_variables:
        print("SAR co-spectra, cross-spectra, MACS and Cut Off")
        lut = spectrum_tools.make_SAR_spectra(
            ws,
            model,
            obs_geo,
            wn,
            par,
            k_r=2*np.pi * co.f_c / co.c,
            fetch=fetch,
            progress_bar=False,
        )
        
        lut = lut.assign_coords({'iwa': _iwa})
        lut = lut.assign_coords({'wnd_dir': ('az', model['wnd_dir'][:,0])})
        lut = lut.swap_dims({'az':'wnd_dir'})
        lut = lut.drop_vars('az')
        lut['inc'] = lut['inc'].sel(sat='S1').squeeze()
        lut = lut.swap_dims({'grg':'inc'})
        lut = lut.drop_vars('grg')
        if 'bist_ang' in lut:
            lut = lut.drop_vars('bist_ang')
        if 'phi_s_me' in lut:
            lut = lut.drop_vars('phi_s_me')
        
        # Save output
        write_tools.save_lut(lut, out_path, ["MACS", "cutoff"], par)



def run_inversion(inv_config_path, overrides=None):
    """Run the L2 wind and current retrieval.

    Parameters
    ----------
    inv_config_path : str or os.PathLike
        Path to the inversion configuration file.
    overrides : dict, optional
        Configuration attributes to replace in both inversion and linked
        forward-model settings, used for batch workflows.

    Returns
    -------
    None
        L2 NetCDF data and a PDF report are written to the configured run
        directory.

    The function reads L1 products and a GMF LUT, obtains a wind prior from the
    coupled input scene, retrieves wind and surface currents, and
    saves L2 outputs and a report.
    """
    
    # -- Read params
    par, par_fwd    = read_inv_config(inv_config_path, overrides)
    run_dir         = getattr(par,'run_dir')

    # -- Read L1 data
    print('Read L1 data')
    l1 = read_tools.read_L1_xr(par)
    
    # Read some attributes from the L1 data
    longitude        = l1['lon'].values
    latitude         = l1['lat'].values
    az               = l1['az'].values
    grg              = l1['grg'].values
    incidence        = l1['inc'].loc[:,'S1'].values
    
    # -- Read LUTs
    print('Interpolate lookup tables')
    lut = read_tools.read_lut(par)
    lut = lut_tools.prepare_lut(lut,par)
    
    # -- Read prior(s)
    # This is used as an initial guess for the wind direction and speed. 
    # Operationally this would come from a numerical weather model
    # Also used for performance assessment in postprocessing
    if os.path.isfile(os.path.join(run_dir,'input_scene','input_scene.nc')):
        print('Reading input scene from', os.path.join(run_dir,'input_scene','input_scene.nc'))
        input_scene = xr.open_dataset(os.path.join(run_dir,'input_scene','input_scene.nc'))
        
    else:
        model, _    = scene_tools.read_scene(par_fwd)
        input_scene = xr.Dataset(
            data_vars = {
                'wnd_u': (('az','grg'), model['wnd_u']),
                'wnd_v': (('az','grg'), model['wnd_v']),
            },
            coords = {
                "az": model['az'], 
                "grg": model['grg'], 
                "latitude": (("az","grg"), model['lat']), 
                "longitude": (("az","grg"), model['lon']),
                "phi_r": (("az","grg"), model['phi_r']),
            },
        )
    
    if input_scene.sizes != l1[['az','grg']].sizes:
        print('Warning: input scene and L1 data are different sizes! Interpolating...')    
        input_scene = input_scene.interp(az=l1['az'],grg=l1['grg'])
        
    if 'phi_r' not in l1:
        l1['phi_r']  = input_scene['phi_r']
        
    dir0    = np.arctan2(input_scene['wnd_v'].values, input_scene['wnd_u'].values)
    norm0   = np.sqrt(input_scene['wnd_v'].values**2 + input_scene['wnd_u'].values**2)

    # -- Compute Geometry
    print('Compute geometry')
    obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), incidence, dau=getattr(par,'dau'), ascending=getattr(par,'ascending',True))

    # -- Retrieve wind
    print('Retrieve wind')
    l2_out      = retrieval_tools.retrieve_wind(l1, lut, norm0, dir0, par)
    wnd_u       = l2_out['wnd_u']
    wnd_v       = l2_out['wnd_v']
    wave_dop    = l2_out['wave_dop']
    
    if getattr(par,'pol') == 'dual':
        wave_dop = l2_out['wave_dop_dp']

    # -- Retrieve current
    print('Retrieve currents')
    tsc_u, tsc_v = retrieval_tools.retrieve_tsc(l1, wave_dop, obs_geo, par)

    # Current gradients
    vort, div = retrieval_tools.estimate_tsc_gradients(np.stack((tsc_u,tsc_v),axis=-1), latitude, par)

    # -- Save output
    # Note some ouput fields are already set by retrieve_wind()
    print('Saving outputs')
    l2_out['wnd_u']     = wnd_u
    l2_out['wnd_v']     = wnd_v
    l2_out['tsc_u']     = tsc_u
    l2_out['tsc_v']     = tsc_v
    l2_out['vort']      = vort
    l2_out['div']       = div
    l2_out['longitude'] = longitude
    l2_out['latitude']  = latitude
    l2_out['az']        = az
    l2_out['grg']       = grg
    l2_out['scenario']  = getattr(par_fwd,'scenario')
    l2_out['spec_run']  = getattr(par_fwd,'spec_run')
    l2_out['phi_r']     = l1['phi_r'].values
    l2_out['wind_type'] = 'U10s'

    write_tools.save_L2(l2_out, par)
    postprocessing.write_report_inv(par,par_fwd)
    
def read_fwd_config(fwd_config):
    """Load and complete a forward-model configuration.

    Parameters
    ----------
    fwd_config : str or os.PathLike
        Path to the forward-model configuration file.

    Returns
    -------
    drama.io.cfg.ConfigFile
        Configuration populated with mission-derived parameters, run paths,
        and normalized product-sampling values.

    The function resolves the selected mission sections and derives values
    needed by geometry construction and output generation.
    """
    par = cfg.ConfigFile(fwd_config)
    
    # Clean inputs
    # FIXME: this is a bit stupid
    if type(getattr(par,'k_l')) is str:
        if getattr(par,'k_l') == 'None':
            setattr(par,'k_l',None)

    l1_variables = getattr(par,'l1_variables')
    l1_variables = [s.lstrip() for s in l1_variables]
    setattr(par,'l1_variables',l1_variables)


    # Mission config
    mission_config = cfg.ConfigFile(getattr(par,'mission_config_file'))
    rx_cpc_name = getattr(par,'rx_cpc_name')
    rx_ipc_name = getattr(par,'rx_ipc_name')
    # I am going to the parameter the relevant sections of the mission
    # configuration file
    setattr(par,'rx_cpc', getattr(mission_config, rx_cpc_name))
    setattr(par,'rx_ipc', getattr(mission_config, rx_ipc_name))
    setattr(par,'tx', getattr(mission_config, 'sentinel'))
    dau = getattr(getattr(mission_config,'formation_primary'),'dau')[0]
    setattr(par,'dau',dau)
    b_ati = getattr(getattr(mission_config,rx_cpc_name),'azimuth_spacing') * 2
    setattr(par,'b_ati',b_ati)
    f0 = getattr(getattr(mission_config,'sentinel'),'f0')
    setattr(par,'f0',f0)

    # Azimuth resolution
    az_res_dct = {"WM": 5, "IWS": 20, "IWS_test": 20}
    setattr(par,'az_res',az_res_dct[getattr(par,'mode')])
    setattr(par,'grg_res',5)
    
    # Sparse WV scene: one cell per imagette, so no averaging over cells
    if getattr(par,'model_reader') == 'wv_mode_ifremer':
        if list(getattr(par,'spec_samp')) != [1, 1]:
            print('Warning: the wv_mode_ifremer reader needs spec_samp = [1, 1], overriding.')
        setattr(par,'spec_samp',[1,1])

    # If wave mode, make sure sampling is correct
    elif getattr(par,'mode') == 'WM':
        if np.abs((getattr(par,'sizer')[1] - getattr(par,'sizer')[0]) - 20e3) > 0.1:
            print('Warning: Wave mode selected but range extent does not match.')
            
        if np.abs((getattr(par,'sizeaz')[1] - getattr(par,'sizeaz')[0]) - 20e3) > 0.1:
            print('Warning: Wave mode selected but azimuth extent does not match.')
            
        if np.any(getattr(par,'spec_samp')) != 20.0:
            print('Warning: Wave mode selected but sampling parameters do not match, overriding.')
            setattr(par,'spec_samp',[20,20])

    # -- Set path variables
    # Result directory
    run_name = getattr(par,'run_name')
    run_dir = os.path.join(getattr(par,'main_path'),'RESULTS',run_name)
    setattr(par,'run_dir',run_dir)

    # Filename pattern for output generated by this run
    spec_samp = [int(getattr(par,'spec_samp')[0]),int(getattr(par,'spec_samp')[1])]
    setattr(par,'spec_samp',spec_samp)

    return par

def read_inv_config(inv_config, overrides=None):
    """Load inversion settings and derive their run and mission parameters.

    Parameters
    ----------
    inv_config : str or os.PathLike
        Path to the inversion configuration file.
    overrides : dict, optional
        Configuration attributes to replace after loading the file.

    Returns
    -------
    params_inv : drama.io.cfg.ConfigFile
        Inversion configuration populated with formation separation, ATI
        baseline, radar frequency, orbit direction, L1 resolution and run
        directory.
    params_fwd : drama.io.cfg.ConfigFile
        Linked forward configuration.

    The function reads the linked forward configuration to obtain mission
    context, then resolves the inversion output directory.
    """
    params_inv = cfg.ConfigFile(inv_config)
    
    # -- Check for parameter overrides (for modifying params in batch scripts)
    if overrides is not None:
        for key, value in overrides.items():
            setattr(params_inv, key, value)
            print(f'Overriding config option {key}: {value}')
    
            if key == 'run_name':
                run_dir = os.path.join(getattr(params_inv,'fwd_model_dir'),value)
                setattr(params_inv,'run_dir',run_dir)
    
                if not os.path.exists(run_dir):
                    os.makedirs(run_dir)

    else:
        run_dir = os.path.join(getattr(params_inv,'fwd_model_dir'),getattr(params_inv,'run_name'))
        setattr(params_inv,'run_dir',run_dir)

    # -- Fwd model params
    param_file_fwd  = getattr(params_inv,'fwd_config_file')
    if param_file_fwd is None:
        param_file_fwd = os.path.join(run_dir,'cfg','fwd_params.cfg')
        setattr(params_inv,'fwd_config_file',param_file_fwd)
    params_fwd      = cfg.ConfigFile(param_file_fwd)
    ascending       = getattr(params_fwd,'ascending',True)
    setattr(params_inv,'ascending',ascending)
    l1_resolution   = getattr(params_fwd,'l1_resolution')
    setattr(params_inv,'l1_resolution',l1_resolution)

    # -- Mission config
    mission_cfg_file = getattr(params_inv,'mission_config_file')
    if mission_cfg_file is None:
        mission_cfg_file = os.path.join(run_dir,'cfg','mission_config.cfg')
        setattr(params_inv,'mission_config_file',mission_cfg_file)
    mission_config = cfg.ConfigFile(mission_cfg_file)
    rx_cpc_name = getattr(params_fwd,'rx_cpc_name')
    dau = getattr(getattr(mission_config,'formation_primary'),'dau')[0]
    setattr(params_inv,'dau',dau)
    b_ati = getattr(getattr(mission_config,rx_cpc_name),'azimuth_spacing') * 2
    setattr(params_inv,'b_ati',b_ati)
    f0 = getattr(getattr(mission_config,'sentinel'),'f0')
    setattr(params_inv,'f0',f0)
    

    return params_inv, params_fwd

def read_lut_cfg(lut_cfg_path):
    """Load the LUT configuration and derive its mission parameters and paths.

    Parameters
    ----------
    lut_cfg_path : str or os.PathLike
        Path to the LUT configuration file.

    Returns
    -------
    drama.io.cfg.ConfigFile
        LUT configuration with ``dau``, ``b_ati`` (twice the azimuth spacing of
        the ``rx_cpc_name`` section), ``f0``, resolutions and output directory
        set. Current Doppler is switched off.
    """

    par = cfg.ConfigFile(lut_cfg_path)

    # Mission config
    mission_config = cfg.ConfigFile(getattr(par,'mission_config_file'))
    dau = getattr(getattr(mission_config,'formation_primary'),'dau')[0]
    setattr(par,'dau',dau)
    rx_cpc_name = getattr(par,'rx_cpc_name')
    b_ati = getattr(getattr(mission_config,rx_cpc_name),'azimuth_spacing') * 2
    setattr(par,'b_ati',b_ati)
    f0 = getattr(getattr(mission_config,'sentinel'),'f0')
    setattr(par,'f0',f0)

    # Azimuth resolution
    az_res_dct = {"WM": 5, "IWS": 20, "IWS_test": 20}
    setattr(par,'az_res',az_res_dct[getattr(par,'mode')])
    setattr(par,'grg_res',5)

    # Convert date to string
    setattr(par,'date',str(getattr(par,'date')))

    # Set output paths
    lut_dir = os.path.join(getattr(par,'main_path'),'RESULTS','LUTs')
    res_dir = os.path.join(lut_dir,getattr(par,'date'))
    setattr(par,'res_dir',res_dir)

    # Spectrum for LUT is elfouhaily/'LUT'
    setattr(par,'spec_model','LUT')
    
    # No currents
    setattr(par,'add_current_Doppler',False)

    # Fix some parameter data types
    spec_samp = getattr(par,'spec_samp').astype(int)
    setattr(par,'spec_samp',spec_samp)

    try: k_l = getattr(par,'k_l')
    except AttributeError:
        setattr(par,'k_l',None)

    return par

def generate_l1b_from_intermediate(fwd_config_path):
    """ Runs the radar model to (re-)generate an L1b result by loading a pre-existing intermediate file. 
    This allows you to add L1b variables or change system noise without rerunning the entire forward model.
    -----------
    Parameters:
    fwd_config_path: string
        Path to forward configuration file containing settings for 
        the forward model run.
    
    Returns:
    None
    """
    par      = read_fwd_config(fwd_config_path)

    # Check if a result already exists
    run_dir  = getattr(par,'run_dir')
    scenario = getattr(par,'scenario')
    spec_run = getattr(par,'spec_run')
    run_name = getattr(par,'run_name')
    dau      = getattr(par,'dau')
    inc_near = np.deg2rad(getattr(par,'inc_near'))
    int_file = os.path.join(run_dir,'intermediate',f'intermediate_vars_nonoise_{scenario}_{spec_run}_{run_name}_{int(dau/1000):03d}.nc')

    if os.path.isfile(int_file):
        print('Intermediate L1b results found.')
        l1b_sim = xr.open_dataset(int_file)
        
        print("Build observation and geometry")
        obs_geo = obs_tools.build_geometry(getattr(par,'mission_config_file'), inc_near, dau=dau, ascending=getattr(par,'ascending',True))

        # Radar performance model
        fstr_dual, fstr_ati, fstr_s1 = obs_tools.build_performance_file(par)   
        
        # Geometry and performance objects
        dgeom = {
                "obs_geo": obs_geo,
                "fstr_dual": fstr_dual,
                "fstr_ati": fstr_ati,
                "fstr_s1": fstr_s1,
            }

        # Simulate system noise
        print("Run radar model")
        l1b_noisy = bkscatter_doppler.add_noise(l1b_sim, par, dic_geom=dgeom) 
                
        # Save noisy L1b data
        write_tools.save_l1b(l1b_noisy, par, noise=1)
        
        # if getattr(par,'save_report'):
        #     postprocessing.write_report_fwd(par)
        
    else:
        raise(FileNotFoundError('No intermediate file found! Check input parameters.'))