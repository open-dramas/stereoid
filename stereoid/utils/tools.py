import logging
import sys
import os
import numpy as np
from typing import Optional
import xarray as xr
from scipy.interpolate import griddata
from scipy.ndimage import gaussian_filter

# Define logger level for debug purposes
logger = logging.getLogger(__name__)

# Because python is stupid, I define my own "arange" function
def arange_phil(start,stop,step):
    num = 1+int(np.round((stop-start)/step))
    return np.linspace(start, stop, num, endpoint=True)

def load_python_file(file_path: str):
    """Load a file and parse it as a Python module."""
    # REVIEW: wouldn't it be better if we used ConfigParser instead?
    if not os.path.exists(file_path):
        raise IOError('File not found: {}'.format(file_path))

    full_path = os.path.abspath(file_path)
    python_filename = os.path.basename(full_path)
    module_name, _ = os.path.splitext(python_filename)
    module_dir = os.path.dirname(full_path)
    if module_dir not in sys.path:
        sys.path.append(module_dir)

    module = __import__(module_name, globals(), locals(), [], 0)
    return module


def progress(n0: int, n1: int, step: Optional[int]=1,
             progress_bar: Optional[bool]=True):
    """Return an iterable over a range, with a progress bar if requested.

    Parameters
    ----------
    n0, n1 : int
        Start and end of the range.
    step : int, default=1
        Step size.
    progress_bar : bool, default=True
        Wrap the range in ``tqdm``. Falls back to a plain range when ``tqdm`` is
        not installed.

    Returns
    -------
    iterable of int
        ``range(n0, n1, step)``, optionally wrapped in ``tqdm``.
    """
    try:
        from tqdm import tqdm
    except ImportError:
        progress_bar = False
        logger.error('tqdm not available to display progress bar')
    if progress_bar is True:
        progress = tqdm(range(n0, n1, step))
    else:
        progress = range(n0, n1, step)
    return progress


def initialize_parameters(p):
    p.run_id = getattr(p, '', None)
    return None


def print_info_spec(spec_type: str):
    """Log which spectral components are used for a spectrum type.

    Parameters
    ----------
    spec_type : str
        ``'SWAN_noneq'``, ``'WW3'``, ``'Elf_noneq'`` or ``'LUT'``. Other values
        log nothing.
    """
    if spec_type == "SWAN_noneq":
        logger.info(
            "Non_equilibrium spectrum from SWAN \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "Transfer functions to alter short waves by currents"
        )
    if spec_type == "WW3":
        logger.info(
            "Non_equilibrium spectrum from WWIII \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "Elfouhaily non-equilibrium spectrum used for wave-breaking fraction"
            "Transfer functions to alter short waves by currents"
        )
    if spec_type == "Elf_noneq":
        logger.info(
            "Non-equilibrium spectrum from Elfouhaily \n"
            "Non-local wind used for Kudryavtsev spectrum \n"
            "Transfer functions to alter short waves by currents and wind anomalies"
        )
    if spec_type == "LUT":
        logger.info(
            "Non_equilibrium spectrum from Elfouhaily \n"
            "Local wind used for Kudryavtsev spectrum \n"
            "No transfer functions"
        )

def dic2xarray(dic_in,key,par):
    
    l1_res      = getattr(par,'l1_resolution')
    sizeaz      = getattr(par,'sizeaz')
    sizer       = getattr(par,'sizer')
    grg         = np.arange(sizer[0],sizer[1],l1_res)
    az          = np.arange(sizeaz[0],sizeaz[1],l1_res)
    lat         = dic_in['model']['lat']
    lon         = dic_in['model']['lon']
    # inc         = dic_in['inc']
    # bist_ang    = dic_in['bist_ang']


    data = np.stack([np.stack([ dic_in[key]['S1']['H'],
                                dic_in[key]['HA']['m'],
                                dic_in[key]['HB']['m']],axis=2),
                     np.stack([ dic_in[key]['S1']['V'],
                                dic_in[key]['HA']['M'],
                                dic_in[key]['HB']['M']],axis=2)],
                    axis=3)
    
    xr_out = xr.DataArray(  data,
                            dims=('az','grg','sat','pol'), 
                            coords={
                                "az":az, 
                                "grg":grg, 
                                "lat":(("az","grg"),lat), 
                                "lon":(("az","grg"),lon), 
                                "sat":['S1','HA','HB'],
                                "pol":['m','M'],
                                # "inc":(("grg","sat"),inc),
                                # "bist_ang":(("grg","sat"),bist_ang)
                            },
    )
    xr_out = xr_out.rename(key)
    xr_out = xr_out.to_dataset(promote_attrs=True)

    return xr_out

def xarray2dict(xr_in,key):
    
    shp_az  = xr_in.sizes['az']
    shp_grg = xr_in.sizes['grg']
    shp = [shp_az,shp_grg]

    dic_out =  {"S1": {"H": np.zeros(shp), "V": np.zeros(shp)}, 
                "HA": {"m": np.zeros(shp), "M": np.zeros(shp)}, 
                "HB": {"m": np.zeros(shp), "M": np.zeros(shp)}}

    dic_out['S1']['H'] = np.array(xr_in[key].loc[dict(sat='S1',pol='m')])
    dic_out['S1']['V'] = np.array(xr_in[key].loc[dict(sat='S1',pol='M')])
    dic_out['HA']['m'] = np.array(xr_in[key].loc[dict(sat='HA',pol='m')])
    dic_out['HA']['M'] = np.array(xr_in[key].loc[dict(sat='HA',pol='M')])
    dic_out['HB']['m'] = np.array(xr_in[key].loc[dict(sat='HB',pol='m')])
    dic_out['HB']['M'] = np.array(xr_in[key].loc[dict(sat='HB',pol='M')])

    return dic_out

def interpolate_nans_2d(data, method='nearest'):
    # get known values to set the interpolator
    x, y = np.indices(data.shape)
    x = x.flatten()
    y = y.flatten()
    values = data.flatten()

    # Mask to find valid (non-nan) values
    mask = ~np.isnan(values)
    
    interpolated = griddata(points=(x[mask], y[mask]),values=values[mask], xi=(x, y), method=method)
    return interpolated.reshape(data.shape)

def fill_nans_nearest(arr):
    # Fill nans in a 2D array with nearest value
    
    # mask = np.isnan(arr)
    # idx = np.where(~mask,np.arange(mask.shape[1]),0)
    # np.maximum.accumulate(idx,axis=1, out=idx)
    # out = arr[np.arange(idx.shape[0])[:,None], idx]
    
    mask = np.isnan(arr)
    cols = arr.shape[1]

    fwd = np.where(~mask, np.arange(cols), 0)
    np.maximum.accumulate(fwd, axis=1, out=fwd)

    bwd = np.where(~mask, np.arange(cols), cols-1)
    np.minimum.accumulate(bwd[:, ::-1], axis=1, out=bwd[:, ::-1])

    # Use forward index unless the original position was NaN AND no forward value existed.
    # A forward "no value" case is when arr[row, fwd[row,col]] is still NaN.
    # In that case, use backward.
    pick_fwd = ~np.isnan(arr[np.arange(arr.shape[0])[:, None], fwd])
    idx = np.where(pick_fwd, fwd, bwd)

    out = arr[np.arange(arr.shape[0])[:, None], idx]

    return out

def sort_dataset(ds):
    """Put the satellite and polarization dimensions in canonical order.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with ``sat`` and ``pol`` coordinates.

    Returns
    -------
    xarray.Dataset
        Dataset ordered as ``sat = ['S1', 'HA', 'HB']`` and
        ``pol = ['m', 'M']``.
    """
        
    # sat
    order = ['S1','HA','HB']
    ds = ds.sel(sat=order)

    # pol
    order = ['m','M']
    ds = ds.sel(pol=order)

    return ds

def haversine_distances(coords):
    """
    Calculates the total great-circle distance using the Haversine formula.
    `coords` should be a Nx2 NumPy array of [lat, lon] in degrees.
    Returns distance in meters.
    """
    R = 6371e3  # Earth's radius in m

    coords = np.radians(coords)  # Convert degrees to radians
    lat = coords[:, 0]
    lon = coords[:, 1]

    # Calculate differences between consecutive points
    dlat = np.diff(lat)
    dlon = np.diff(lon)

    lat1 = lat[:-1]
    lat2 = lat[1:]

    # Haversine formula
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    distance = R * c  # Element-wise distance between each consecutive pair
    
    # Insert 0 at the beginning and compute cumulative sum
    cumulative_distances = np.insert(np.cumsum(distance), 0, 0.0)
    
    return cumulative_distances

def nan_gaussian_filter(data, sigma, axes=(0,1)):
    """Apply Gaussian smoothing without treating missing values as zeros.

    Parameters
    ----------
    data : numpy.ndarray
        Input array that may contain NaNs.
    sigma : float or sequence[float]
        Gaussian standard deviation supplied to SciPy's filter.
    axes : tuple[int, ...], default=(0, 1)
        Axes along which to apply the filter.

    Returns
    -------
    numpy.ndarray
        Smoothed array with NaNs retained where no finite samples contribute.

    The function filters zero-filled data and a finite-value mask separately,
    then divides the filtered values by their local valid-sample weights.
    """
    mask = np.isfinite(data).astype(float)
    data_filled = np.nan_to_num(data, nan=0.0)

    num = gaussian_filter(data_filled, sigma=sigma, mode='nearest', axes=axes)
    den = gaussian_filter(mask,        sigma=sigma, mode='nearest', axes=axes)

    with np.errstate(invalid='ignore', divide='ignore'):
        result = num / den
        result[den == 0] = np.nan

    return result