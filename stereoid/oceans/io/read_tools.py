import os
import numpy as np
import drama.utils.resample as dr_resample # type: ignore
import stereoid.utils.tools as tools
from stereoid.oceans.inversion.retrieval_tools import nan_gaussian_filter
import xarray as xr

def reconstruct_compressed_icsm(
    path,
    vars = ["cospec_r", "crspec_r", "crspec_i"],
):
    """
    Opens ICSM NetCDF file and reconstructs symmetric SAR spectra.

    Parameters
    ----------
    path : str or Path
        Path to NetCDF file.
    vars : iterable of str
        Names of variables to reconstruct.
    Returns
    -------
    xr.Dataset
        Dataset with reconstructed symmetric variables.
    """
    icsm_in = xr.open_dataset(path,engine='h5netcdf',chunks={})
    new_vars = {}
    kx = np.append(-np.flip(icsm_in['kx'].values[1:]), icsm_in['kx'].values)

    for var in vars:
        neg = icsm_in[var].isel(kx=slice(1, None))
        neg = neg.isel(kx=slice(None, None, -1),ky=slice(None,None,-1))
        neg = neg.assign_coords(kx=-neg['kx'])
        neg = neg.assign_coords(ky=icsm_in['ky'])
        if var == "crspec_i":
            neg = -1*neg
        full = xr.concat([neg, icsm_in[var]], dim="kx",join='outer')
        full = full.assign_coords(kx=kx)
        new_vars[var] = full
        
    icsm = xr.Dataset(new_vars, coords={**icsm_in.coords, "kx": kx})

    return icsm


def read_lut(par):
    """Load the geophysical model function lookup table.

    Parameters
    ----------
    par : drama.io.cfg.ConfigFile
        Inversion settings specifying the LUT directory, filename, and
        polarization mode.

    Returns
    -------
    xarray.Dataset
        Lookup table with normalized incidence, wind-direction, wind-speed,
        inverse-wave-age, satellite, and polarization dimensions.

    The function removes unused polarization fields and renames coordinates
    and variables to the conventions used by the retrieval. Currently, the
    implementation opens a hard-coded LUT path rather than the configured
    path attributes.
    """
    lut_directory   = getattr(par,'lut_directory')
    lut_pattern     = getattr(par,'lut_pattern')
    lut_path        = os.path.join(lut_directory, lut_pattern)
    lut             = xr.open_dataset('/Users/pconroy/postdoc/projects/develop_swb/LUT/20260501/lut_20260501_companion350km.nc')
    # lut             = xr.open_dataset(lut_path)
    
    if 'nrcs' in lut:
        if getattr(par,'pol') == 'dual':
            lut = lut.drop_vars('cov_i')
        else:
            lut = lut.drop_vars('cov_r')
            lut = lut.drop_vars('cov_i')
            lut = lut.drop_vars('nrcs_bragg')
    
    if 'inc' in lut:
        lut['inc'] = lut['inc']*180/np.pi
        lut = lut.rename_dims({'inc':'incidence'})
        lut = lut.rename_vars({'inc':'incidence'})
        
    if 'wnd_dir' in lut:
        lut['wnd_dir'] = lut['wnd_dir']*180/np.pi
        lut = lut.rename_dims({'wnd_dir':'wind_direction'})
        lut = lut.rename_vars({'wnd_dir':'wind_direction'})
        
    if 'wnd_speed' in lut:
        lut = lut.rename_dims({'wnd_speed':'wind_norm'})
        lut = lut.rename_vars({'wnd_speed':'wind_norm'})
        
    if 'cutoff' in lut:
        lut = lut.rename_vars({'cutoff':'cut_off'})
        
    if 'rmacs' in lut and 'imacs' in lut:
        lut['macs_ratio'] = lut['imacs']/lut['rmacs']
        lut = lut.drop_vars('rmacs')
        lut = lut.drop_vars('imacs')
    else:
        lut['macs_ratio'] = np.imag(lut['macs'])/np.real(lut['macs'])
    
    order = ['incidence', 'wind_direction', 'wind_norm', 'iwa', 'sat', 'pol']
    lut = lut.transpose(*order)
                    
    return lut

def read_lut_old(par):
    # retained for backwards compatability with old LUTs
    lut_directory   = getattr(par,'lut_directory')
    lut_pattern     = getattr(par,'lut_pattern')
    sat             = ['S1','HA','HB']
    pol             = ['m','M']
    lut             = xr.Dataset(coords={'sat': sat,'pol': pol})
    
    for prod in ('nrcs', 'dop', 'imacs', 'cut_off'):
        lut_file    = f'{prod}_{lut_pattern}'
        lut_path    = os.path.join(lut_directory, lut_file)
        data_in     = xr.open_dataset(lut_path)
        coords      = data_in.coords
        if prod == 'nrcs':
            lut = lut.expand_dims(coords)
        
        if prod == 'imacs':
            _prod = 'macs'
        else:
            _prod = prod

        shape = [lut.sizes[c] for c in coords]
        shape.append(3) # sat
        shape.append(2) # pol
        if _prod == 'macs':
            lut = lut.assign({_prod: (('incidence','wind_direction','wind_norm','wave_age','sat','pol'), 
                                     np.nan*np.ones(shape)+1j*np.nan*np.ones(shape))})
        else:
            lut = lut.assign({_prod: (('incidence','wind_direction','wind_norm','wave_age','sat','pol'), 
                                     np.nan*np.ones(shape))})
        
        for _sat in sat:
            for _pol in pol:
                if _sat == 'S1' and _pol == 'm':
                    key = _prod + '_' + _sat + '_H'
                elif _sat == 'S1' and _pol == 'M':
                    key = _prod + '_' + _sat + '_V'
                else:
                    key = _prod + '_' + _sat + '_' + _pol
                
                if prod == 'imacs':
                    lut[_prod].loc[dict(sat=_sat,pol=_pol)] = data_in[f'real_{key}'] + 1j*data_in[f'imag_{key}']
                else:
                    lut[_prod].loc[dict(sat=_sat,pol=_pol)] = data_in[key]
                    
    lut = lut.rename({'wave_age': 'iwa'})
    return lut



def read_L1_xr(l1_dir: str, par):
    """Load L1b observations and resample L1c fields onto their grid.

    Parameters
    ----------
    l1_dir : str
        Run directory containing the ``L1b`` and ``L1c`` product folders.
    par : drama.io.cfg.ConfigFile
        Inversion settings for polarization selection and optional L1c
        filtering.

    Returns
    -------
    xarray.Dataset
        Merged NRCS/covariance, Doppler, MACS, cutoff, and coordinate data on
        the L1b azimuth/range grid.

    The function selects products by filename prefix, applies configured
    filtering, resamples L1c fields to the L1b resolution, and sorts the result.
    """
    
    filt_cutoff = getattr(par,'filt_cutoff')
    filt_macs   = getattr(par,'filt_macs')
    
    l1 = xr.Dataset()
    # -- Read dirs
    l1b_dir     = os.path.join(l1_dir,'L1b')
    l1c_dir     = os.path.join(l1_dir,'L1c')
    contents    = os.listdir(l1b_dir)

    # -- NRCS/COV
    if getattr(par,'pol') == 'dual':
        idx     = next(i for i, s in enumerate(contents) if s.startswith('COV'))
    else:
        idx     = next(i for i, s in enumerate(contents) if s.startswith('NRCS'))
    nrcs_file   = contents[idx]
    l1          = xr.merge([l1,xr.open_dataset(os.path.join(l1b_dir,nrcs_file))],compat='override',combine_attrs='override')
    shape_l1b   = [l1.sizes['az'],l1.sizes['grg']]

    # -- Doppler
    idx         = next(i for i, s in enumerate(contents) if s.startswith('GDC'))
    dop_file    = contents[idx]
    l1          = xr.merge([l1,xr.open_dataset(os.path.join(l1b_dir,dop_file))],compat='override',combine_attrs='override')
    
    # -- Cutoff
    contents    = os.listdir(l1c_dir)
    idx         = next(i for i, s in enumerate(contents) if s.startswith('cut_off'))
    cutoff_file = contents[idx]
    cutoff_data = xr.open_dataset(os.path.join(l1c_dir,cutoff_file))       
    l1          = l1.assign({"cut_off": (("az","grg","sat","pol"), np.nan*np.ones_like(l1['nrcs'].values) )})

    # Filter and resample cutoff
    for sat in cutoff_data['sat']:
        for pol in cutoff_data['pol']:
            if 'cut_off' in cutoff_data:
                cutoff = cutoff_data['cut_off'].sel(dict(sat=sat,pol=pol)).values
            else:
                cutoff = cutoff_data['cutoff'].sel(dict(sat=sat,pol=pol)).values
            if getattr(par,'filter_l1c'):
                cutoff = nan_gaussian_filter(cutoff,sigma=filt_cutoff)
            
            l1['cut_off'].loc[dict(sat=sat,pol=pol)] = dr_resample.lincongrid2d(cutoff, shape_l1b)
            
            # this removes the iwa dependence, so that cut_off is not used in the minimization
            if getattr(par,'no_iwa') == 1:
                l1['cut_off'].loc[dict(sat=sat,pol=pol)]=0
                print('Warning! No iwa considered. Only for retrieval type 2.')
    
    # -- MACS
    idx         = next(i for i, s in enumerate(contents) if s.startswith('MACS'))
    imacs_file  = contents[idx]
    macs_data   = xr.open_dataset(os.path.join(l1c_dir,imacs_file))
    l1          = l1.assign({"macs": (("az","grg","sat","pol"),    np.nan*np.ones_like(l1['nrcs'].values) 
                                                              + 1j*np.nan*np.ones_like(l1['nrcs'].values) )})

    # Filter and resample MACS
    for sat in macs_data['sat']:
        for pol in macs_data['pol']:

            if 'macs' in macs_data.data_vars:
                macs_data = macs_data.assign({'rmacs': (('az','grg','sat','pol'), macs_data.macs.values['r'])})
                macs_data = macs_data.assign({'imacs': (('az','grg','sat','pol'), macs_data.macs.values['i'])})

            rmacs = macs_data['rmacs'].sel(dict(sat=sat,pol=pol)).values
            imacs = macs_data['imacs'].sel(dict(sat=sat,pol=pol)).values
            
            # Think this is allowed because real and imag components are orthogonal
            if getattr(par,'filter_l1c'):
                rmacs = nan_gaussian_filter(rmacs, sigma=filt_macs)
                imacs = nan_gaussian_filter(imacs, sigma=filt_macs)
            
            rmacs_resamp = dr_resample.lincongrid2d(rmacs, shape_l1b)
            imacs_resamp = dr_resample.lincongrid2d(imacs, shape_l1b)
            macs = rmacs_resamp + 1j*imacs_resamp
            l1['macs'].loc[dict(sat=sat,pol=pol)] = macs

    # Make sure everything is sorted correctly
    l1      = tools.sort_dataset(l1)
    order   = ['az','grg','sat','pol']
    l1      = l1.transpose(*order)
    
    if 'longitude' in l1:
        l1 = l1.rename({'longitude':'lon'})
    if 'latitude' in l1:
        l1 = l1.rename({'latitude':'lat'})

    return l1