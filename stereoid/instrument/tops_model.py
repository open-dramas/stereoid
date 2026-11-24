from dataclasses import dataclass
from typing import Union, Optional
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.linalg as linalg
from scipy.interpolate import CubicSpline, RegularGridInterpolator, interp1d
from scipy.signal import butter, filtfilt
from scipy.fft import fft, fftshift
from scipy import integrate
import xarray as xr

import drama.constants as d_constants
import drama.geo.geometry as d_geo
import drama.geo.swath_geo as d_swath_geo
import drama.io.cfg as cfg
from drama.performance.sar import SARModeFromCfg
from drama.performance.sar.azimuth_performance import mode_from_conf
from stereoid.instrument import DCAPerf

import stereoid.instrument.radar_model
from stereoid.instrument.radar_model import ObsGeo
import stereoid.utils.config as st_config


BURST_DURATION = 3  # focus burst length in seconds
BURST_OVERLAP = 0.22  # in seconds
SLC_AZ_SAMPLING = 2e-3  # in seconds
SLC_NR_DEMARC_LINES = 20


@dataclass(frozen=True)
class TOPSParameters:
    """A class to store the TOPS burst parameters"""

    burst_length: float
    overlap_length: float
    burst_duration: float
    overlap_duration: float
    nr_of_bursts: int
    inc_near: npt.NDArray
    inc_far: npt.NDArray
    r_s: npt.NDArray
    burst_sensing_duration: npt.NDArray

    def acq_az_length(self) -> float:
        return (
            self.nr_of_bursts * self.burst_length
            - (self.nr_of_bursts - 1) * self.overlap_length
        )

    def mean_ground_rectilinear_v(self) -> float:
        """Return the mean ground velocity of the burst footprint.

        Returns
        -------
        float
            Burst length divided by burst duration, in metres per second.
        """
        return self.burst_length / self.burst_duration


class TOPSAcquisitions:
    """A class to implement functionality related to extracting and
    mosaicing TOPS bursts."""

    def __init__(
        self,
        parameters: TOPSParameters,
        az_offset: float,
        az_sampling: float = SLC_AZ_SAMPLING,
        nr_demarc_lines: int = SLC_NR_DEMARC_LINES,
        fstr_s1=None,
        fstr_dual=None,
        fstr_ati=None,
        aasr=None,
        obs_geo_normal=None,
        par=None,
    ):
        self.parameters = parameters
        self.az_offset = az_offset
        self.az_sampling = az_sampling
        self.nr_demarc_lines = nr_demarc_lines
        self.aasr = aasr
        self.obs_geo_normal = obs_geo_normal
        self.par = par
        self.radarm = None
        if (
            fstr_s1 is not None
            and fstr_dual is not None
            and fstr_ati is not None
            and par is not None
        ):
            self.radarm = TopsModel(
                np.array([0.0]),
                getattr(par, "l1_resolution"),
                ObsGeo(0.0, 0.0, 0.0),
                fstr_s1,
                fstr_dual,
                fstr_ati,
                par=par,
                az_res=getattr(par, "az_res"),
                prod_res=getattr(par, "l1_resolution"),
                b_ati=getattr(par, "b_ati"),
            )

    def get_burst(
        self,
        subswath: xr.Dataset,
        burst_nr: int,
        demarc: bool = True,
        data_var_name: str = "nrcs",
    ) -> xr.Dataset:
        """
        Retrieve a specific burst from the given subswath dataset.

        Parameters
        ----------
        subswath : xarray.Dataset
            Dataset representing the subswath from which to extract the burst.

        burst_nr : int
            The number of the burst to retrieve. The minimum is 1 and the
            maximum is determined by the number of bursts within the
            acquisition.

        demarc : bool, default=True
            Whether to set the demarcation lines at the burst edges to NaN.

        data_var_name : str, default='nrcs'
            Not used; ``nrcs`` and ``dop`` are always masked.

        Returns
        -------
        xarray.Dataset
            Dataset representing the specified burst.

        Notes
        -----
        This method extracts and returns a specific burst from the provided subswath dataset.
        The burst number (burst_nr) indicates the position of the desired burst.

        Examples
        --------
        >>> burst_data = tops_acqs.get_burst(subswath_data, 2)
        """
        # az_start = subswath.isel(az=0).az.to_numpy()
        az_start                = subswath.starting_az
        burst_length            = self.parameters.burst_length
        overlap_length          = self.parameters.overlap_length
        cycle_time              = 2.75
        subswath_switching_time = 0.01

        # Determine burst boundaries in azimuth
        starting_point  = self.az_offset + az_start
        burst_beginning = starting_point + (burst_nr - 1) * (burst_length - overlap_length)
        burst_end       = starting_point + (burst_nr * burst_length - (burst_nr - 1) * overlap_length)
        az_mask         = (subswath.az >= burst_beginning) & (subswath.az <= burst_end)
        burst           = subswath.isel(az=az_mask)
        
        if burst.az.shape[0] == 0:
            return burst

        demarc_interval = self.az_sampling * self.nr_demarc_lines
        mean_ground_rectilinear_v = self.parameters.mean_ground_rectilinear_v()
        demarc_length = demarc_interval * mean_ground_rectilinear_v
     

        mask_beginning = burst.az < (burst.az.min() + demarc_length)
        mask_end = burst.az > (burst.az.max() - demarc_length)
        mask_demarc = mask_beginning | mask_end

        burst_duration = self.parameters.burst_duration
        burst_overlap = self.parameters.overlap_duration
         
        zero_doppler_time = (burst.az - self.az_offset).to_numpy() / mean_ground_rectilinear_v
        burst = burst.assign_coords(azimuth_time=("az", zero_doppler_time))

        # These are the exact zero-Doppler times of the first and last lines but
        # since we are not interpolating the subswath to these exact values, the
        # first and last values of zero_doppler_time can be different. Store
        # these exact values as attributes.
        switching_time = (subswath.subswath_number - 1) * 0.9
        burst_beginning_zdt = switching_time + (burst_nr - 1) * (burst_duration - burst_overlap)
        burst_end_zdt = (switching_time + burst_nr * burst_duration - (burst_nr - 1) * burst_overlap)
        

        # PC: this value just gets overwritten ?
        # if burst_nr == 1 and subswath.subswath_number == 1:
        #     initial_sensing_time = 0
        # else:
        #     initial_sensing_time = self.parameters.burst_sensing_duration[subswath.subswath_number - 1]
        
        
        
        # Determine subswath initial sensing time
        if subswath.subswath_number == 1:
            initial_sensing_time = 0
        else:
            previous_subswath = subswath.subswath_number - 1
            i_of_previous_subswath = (previous_subswath - 1) % 3
            initial_sensing_time = (np.sum(self.parameters.burst_sensing_duration[: i_of_previous_subswath + 1])
                                 + len(range(i_of_previous_subswath + 1)) * subswath_switching_time)

        # Determine sensing times of first and last lines of the burst    
        first_line_sensing_time = initial_sensing_time + (burst_nr - 1) * cycle_time
        last_line_sensing_time = first_line_sensing_time + self.parameters.burst_sensing_duration[subswath.subswath_number - 1]
        
        # Interpolate the sensing time over the burst duration and assign as a coordinate
        sensing_time = np.interp(
            burst.az,
            np.linspace(burst_beginning, burst_end),
            np.linspace(first_line_sensing_time, last_line_sensing_time),
        )
        burst = burst.assign(sensing_time=("az", sensing_time))
        burst = burst.assign_attrs(
            azimuth_overlap_length = overlap_length,
            first_zdt = burst_beginning_zdt,
            last_zdt = burst_end_zdt,
            first_line_sensing_time = first_line_sensing_time,
            last_line_sensing_time = last_line_sensing_time,
        )

        if demarc:
            burst["nrcs"] = burst.nrcs.where(~mask_demarc, np.nan)
            burst["dop"] = burst.dop.where(~mask_demarc, np.nan)
        
        burst = burst.assign(mask_demarc=mask_demarc)
        return burst

    def get_all_bursts(self, subswath: xr.Dataset, demarc: bool, data_var_name: str):
        """
        Finds all the bursts contained in a scene for a given subswath.

        Parameters
        ----------
        subswath : xarray.Dataset
            Dataset representing the subswath from which bursts are extracted.

        demarc: bool
            ???

        data_var_name: str
            Name of the data variable to address in the burst xr.Dataset, ex. 'nrcs'

        Returns
        -------
        bursts: list of xarray.Dataset(s)
            List containing all of the extracted bursts.

        nBursts: int
            Number of bursts contained in the subswath

        Notes
        -----
        This method iteratively calls get_burst() until a complete burst with no 
        coverage is returned. The bursts are not handled further. 
        """

        bursts = []
        coverage = True
        nBursts = 0

        while coverage == True:
            burst = self.get_burst(subswath, nBursts+1, demarc, data_var_name)
            # if burst.az.shape[0] == 0:
            if burst.az.shape[0] < self.nr_demarc_lines:
                break
            else:
                bursts.append(burst)
                nBursts=nBursts+1
        
        bursts.reverse()

        return bursts, nBursts

    def get_noisy_bursts(
            self,
            subswath, 
            fstr_s1=None,
            fstr_dual=None,
            fstr_ati=None,
            aasr=None,
            obs_geo_normal=None, 
            par=None):
        """Apply the TOPS radar noise model to every burst of a subswath.

        Parameters
        ----------
        subswath : int
            Subswath number to process.
        fstr_s1 : dict, optional
            Sentinel-1 performance files, as returned by ``build_performance_file``.
        fstr_dual : dict, optional
            Companion dual-antenna performance files.
        fstr_ati : dict, optional
            Companion ATI (single phase centre) performance files.
        aasr : object, optional
            Azimuth-ambiguity data with ``inc_v`` and ``aasr_par`` attributes.
            Defaults to the value stored on the instance.
        obs_geo_normal : ObsGeoTrio, optional
            Observation geometries of the full swath. Defaults to the value stored
            on the instance.
        par : drama.io.cfg.ConfigFile, optional
            Forward-model settings providing ``az_res``, ``l1_resolution`` and
            ``b_ati``. Defaults to the value stored on the instance.

        Returns
        -------
        list of xarray.Dataset
            One dataset per burst with noisy ``nrcs`` and ``dop`` fields and their
            standard deviations ``std_nrcs`` and ``std_dop``, plus the ATI time lag
            ``tau_ati``.

        A ``TopsModel`` is created on the first burst and updated with the geometry
        of each subsequent burst. NRCS noise is drawn from the burst-dependent NESZ
        and Doppler noise from the DCA (Sentinel-1) or ATI (companions) performance.
        """

        # FIXME: there are two different obs_geo classes and I dont know what the difference is!

        aasr = self.aasr if aasr is None else aasr
        obs_geo_normal = self.obs_geo_normal if obs_geo_normal is None else obs_geo_normal
        par = self.par if par is None else par
        az_res      = getattr(par,'az_res')
        prod_res    = getattr(par,'l1_resolution')
        b_ati       = getattr(par,'b_ati')
        bursts      = []
        radarm      = self.radarm

        # Iteratively find number of bursts in scene
        _, nr_of_bursts = self.get_all_bursts(subswath, demarc=True, data_var_name='nrcs')
        
        for i in range(1, nr_of_bursts + 1):
            burst = self.get_burst(subswath, i)
            b_drop_nan = burst.where(~burst.mask_demarc, drop=True)
            posting  = (burst.az[1]-burst.az[0]).to_numpy()
            
            obs_geo = ObsGeo(
                b_drop_nan['inc'].sel(sat="S1").values,
                b_drop_nan['inc'].sel(sat="HA").values,
                b_drop_nan['bist_ang'].sel(sat="HA").values,
                ascending=getattr(par, 'ascending', True),
            )

            zero_doppler_time = b_drop_nan.azimuth_time - np.median(b_drop_nan.azimuth_time)
            if radarm is None:
                radarm = TopsModel(
                    zero_doppler_time,
                    posting,
                    obs_geo,
                    fstr_s1,
                    fstr_dual,
                    fstr_ati,
                    par=par,
                    az_res=az_res,
                    prod_res=posting,
                    b_ati=b_ati,
                )
                self.radarm = radarm
            else:
                radarm.update_burst_geometry(zero_doppler_time, posting, obs_geo)
            # Apply noise model to burst
            # sigma_nrcs, nesz = radarm.sigma_nrcs(b_drop_nan.nrcs)
            # b_nrcs = b_drop_nan.nrcs + np.random.randn(*b_drop_nan.nrcs.shape) * sigma_nrcs
            # burst["nrcs"][~burst.mask_demarc] = b_nrcs

            sigma_nrcs, _, nrcs_noisy = radarm.sigma_nrcs(b_drop_nan.nrcs)
            burst["nrcs"][~burst.mask_demarc] = nrcs_noisy

            # Save the nrcs error
            burst = burst.assign({'std_nrcs': (('az','grg','sat','pol'), np.nan*np.ones_like(burst['nrcs'])) })
            burst['std_nrcs'][~burst.mask_demarc] = sigma_nrcs

            # Estimate DCA/ATI performance
            coh, std_dop, tau_ati = radarm.tops_dop_error(b_drop_nan, aasr, obs_geo_normal, par)
            b_dop = b_drop_nan.dop + np.random.randn(*b_drop_nan.dop.shape) * std_dop
            burst['dop'][~burst.mask_demarc] = b_dop

            burst = burst.assign({'tau_ati': (('grg','sat'), tau_ati) })
            b_drop_nan = b_drop_nan.assign({'tau_ati': (('grg','sat'), tau_ati) })

            # Save the doppler error
            burst = burst.assign({'std_dop': (('az','grg','sat','pol'), np.nan*np.ones_like(burst['dop'])) })
            burst['std_dop'][~burst.mask_demarc] = std_dop

            bursts.append(burst)
        
        # bursts.reverse()

        return bursts

    def mosaic(
        self,
        bursts: list,
        remove_overlap: bool,
    ) -> xr.Dataset:
        """
        Mosaic multiple bursts along the azimuth direction.

        Parameters
        ----------
        bursts: list of xarray.Dataset(s)
            List containing all of the bursts to be stitched.

        remove_overlap : bool
            Whether to remove the overlap regions of the bursts.

        Returns
        -------
        xarray.Dataset
            Mosaicked dataset containing bursts concatenated along the azimuth direction.

        Notes
        -----
        This method extracts bursts from the given subswath, removes azimuth overlap,
        and concatenates them along the azimuth direction to create a mosaicked dataset.

        The azimuth overlap length is determined from the attributes of the first burst.

        Examples
        --------
        >>> mosaic_dataset = tops_acqs.mosaic(list_of_bursts)
        """
        
        nr_of_bursts = len(bursts)
        bursts.reverse()
        b1 = bursts[0]
        
        if remove_overlap:
            overlap_length = b1.attrs["azimuth_overlap_length"]
            az_sampling = b1.az[1] - b1.az[0]
            samples_overlap = int(np.floor(overlap_length / az_sampling) / 2)
            if not samples_overlap:
                raise ValueError(
                    "There are no overlapping samples to remove. This can occur then the sampling is too coarse or if the bursts are created without the overlap regions.",
                    overlap_length,
                    az_sampling,
                )
            b1 = b1.isel(az=slice(samples_overlap, -samples_overlap))
            bursts[0] = b1
            for i in range(1, nr_of_bursts):
                bursts[i] = bursts[i].isel(az=slice(samples_overlap, -samples_overlap))
           
        return xr.concat(bursts, dim="az", data_vars='all')
    
    def mosaic_from_subswath(
        self,
        subswath: xr.Dataset,
        nr_of_bursts: int,
        remove_overlap: bool,
        demarc: bool = True,
        data_var_name: str = "nrcs",
    ) -> xr.Dataset:
        """
        Mosaic multiple bursts along the azimuth direction.

        Parameters
        ----------
        subswath : xarray.Dataset
            Dataset representing the subswath from which bursts are extracted.

        nr_of_bursts : int
            Number of bursts to mosaic.

        remove_overlap : bool
            Whether to remove the overlap regions of the bursts.

        Returns
        -------
        xarray.Dataset
            Mosaicked dataset containing bursts concatenated along the azimuth direction.

        Notes
        -----
        This method extracts bursts from the given subswath, removes azimuth overlap,
        and concatenates them along the azimuth direction to create a mosaicked dataset.

        The azimuth overlap length is determined from the attributes of the first burst.
        The specified number of bursts (nr_of_bursts) are processed and mosaicked.

        Examples
        --------
        >>> mosaic_dataset = tops_acqs.mosaic(subswath_data, 3)
        """
        az_sampling = subswath.az[1] - subswath.az[0]
        b1 = self.get_burst(subswath, 1, demarc, data_var_name)
        if remove_overlap:
            overlap_length = b1.attrs["azimuth_overlap_length"]
            samples_overlap = int(np.floor(overlap_length / az_sampling) / 2)
            if not samples_overlap:
                raise ValueError(
                    "There are no overlapping samples to remove. This can occur then the sampling is too coarse or if the bursts are created without the overlap regions.",
                    overlap_length,
                    az_sampling,
                )
            b1 = b1.isel(az=slice(samples_overlap, -samples_overlap))
        lines = np.linspace(0, len(b1.az) - 1, len(b1.az))
        b1 = b1.assign_coords(line=("az", lines))
        b1 = b1.swap_dims({"az": "line"})
        bursts = [b1]
        for i in range(2, nr_of_bursts + 1):
            burst = self.get_burst(subswath, i, demarc, data_var_name)
            if remove_overlap:
                burst = burst.isel(az=slice(samples_overlap, -samples_overlap))
            lines = np.linspace(
                bursts[i - 2].isel(line=-1).line + 1,
                bursts[i - 2].isel(line=-1).line + 1 + len(burst.az) - 1,
                len(burst.az),
            )
            burst = burst.assign_coords(line=("az", lines))
            burst = burst.swap_dims({"az": "line"})
            bursts.append(burst)
        return xr.concat(bursts, dim="line")

    def extract_subswath(
        self, 
        data: xr.Dataset, 
        subswath_nr: int, 
        drop_invalid: Optional[bool] = False
    ) -> xr.Dataset:
        """
        Extract a specific subswath from the given dataset.

        Parameters
        ----------
        data : xarray.Dataset
            The input dataset containing subswaths.

        subswath_nr : int
            The number indicating the subswath to be extracted starting from 1.

        drop_invalid : bool
            If True, the samples that correspond to switching time from the
            previous burst to the current one are dropped. If False, the samples
            at that location are replaced with NaN.

        Returns
        -------
        xarray.Dataset
            Dataset representing the specified subswath.

        Notes
        -----
        This method extracts and returns a specific subswath from the provided xarray dataset.
        The subswath number (subswath_nr) is used to identify the desired subswath.
        """
        subswath_nr -= 1
        inc_near = self.parameters.inc_near[subswath_nr]
        inc_far = self.parameters.inc_far[subswath_nr]
        
        if "sat" in data.dims:
            subswath_mask = ((data.isel(sat=0).inc >= inc_near) & (data.isel(sat=0).inc <= inc_far)).to_numpy()
        else:
            subswath_mask = ((data.inc >= inc_near) & (data.inc <= inc_far)).to_numpy()

        subswath_range_cut = data.isel(grg=subswath_mask)
        subswath_switching_time = 0.9
        mean_ground_rectilinear_v = self.parameters.mean_ground_rectilinear_v()
        azimuth_switching_gap = (subswath_switching_time * mean_ground_rectilinear_v * subswath_nr)
        starting_az = subswath_range_cut.az.min()
        subswath_starting_az = starting_az + azimuth_switching_gap
        subswath_range_cut = subswath_range_cut.assign_attrs(subswath_number=subswath_nr + 1)
        
        subswath = subswath_range_cut.where(subswath_range_cut.az >= subswath_starting_az, np.nan, drop=drop_invalid)
        subswath = subswath.assign_attrs({'starting_az': subswath_starting_az.to_numpy()})

        return subswath

    def tops_synchronization_error(self,data_in,par):
        """Simulate the bistatic clock-synchronization Doppler error for one burst.

        Parameters
        ----------
        data_in : xarray.Dataset
            Burst data with ``az`` and ``grg`` coordinates and a ``sensing_time``
            field in seconds.
        par : drama.io.cfg.ConfigFile
            Settings providing ``clock_err_bw`` (synchronization filter bandwidth in
            hertz) and ``clock_err_power`` (residual phase-error power in deg^2).

        Returns
        -------
        xarray.Dataset
            ``data_in`` merged with ``ati_sync_err``, the ATI Doppler error in hertz
            on ``(az, grg, sat, pol)``. The Sentinel-1 error is zero.

        For each companion, low-pass filtered white noise is scaled to the required
        phase-error power. The time derivative of that phase history is the ATI
        Doppler error, sampled at each pixel's sensing time. See
        Rodrigues-Silva et al. (2024), doi:10.1109/TGRS.2024.3406797.
        """
    
        # Simulates a bistatic clock synchronization error for a 
        # single burst. Ideally we would want a continuous error over the entire
        # scene but the radar model is called per burst, also the clock error signal 
        # could become extremely large in that case. 

        # Refer to Rodrigues-Silva et al. (2024) 0.1109/TGRS.2024.3406797 and
        # Andreas's thesis Chapter 4

        az              = data_in.az
        grg             = data_in.grg
        sensing_time    = data_in['sensing_time'].to_numpy()
        fs              = 50 # Hz, comfortably higher than 3 Hz filter

        # Add a few seconds to the sensing time to avoid edges
        tmin            = np.nanmin(data_in['sensing_time']) - 5
        tmax            = np.nanmax(data_in['sensing_time']) + 5
        delta_f         = 1/(tmax-tmin)
        t               = np.arange(tmin,tmax,1/fs)
        f               = np.arange(-fs/2,fs/2,delta_f)
        
        # Add 1 extra Hz to cutoff to make passband flat
        cutoff          = getattr(par,'clock_err_bw')/2 + 1
        sync_err        = { 'S1': np.zeros_like(sensing_time),
                            'HA': np.zeros_like(sensing_time),
                            'HB': np.zeros_like(sensing_time)
                            }

        for sat in ['HA','HB']:
            # Start with AWGN and LPF it
            noise_in    = np.random.randn(t.shape[0])
            b, a        = butter(6, cutoff, btype='low', analog=False, fs=fs) # type: ignore
            noise_filt  = filtfilt(b, a, noise_in)

            # Calculate required gain
            # Get the initial noise power over the specified bandwidth
            noise_ft    = fftshift(fft(noise_filt*1/fs))
            idx         = np.where(np.abs(f)<=cutoff-1)
            init_power  = integrate.trapezoid(np.power(np.abs(noise_ft[idx]),2),f[idx],delta_f)

            # Residual signal should have PSD 4 deg^2/Hz over [-2,2] = 16 deg^2
            req_power   = getattr(par,'clock_err_power') # default: 16 deg^2
            gain        = np.sqrt(req_power/init_power)
            noise_out   = noise_filt * gain

            # Convert to radians
            noise_out   = noise_out * np.pi/180

            # Estimate the ATI Doppler error
            # The ATI error is caused by the difference in sync phase over the time b_ati.
            # Due to the low-pass nature of the signal, this is essentially a constant slope
            # which can be found by taking the derivative of the sync phase error wrt to time,
            # even though the sampling period is much longer than tau_ati.
            # delta_phi/delta_t_samp = delta_phi_ati/tau_ati

            dphi_dt     = np.diff(noise_out) * fs
            dphi_dt     = np.insert(dphi_dt, 0, 0.)

            # Loop over sensing time and match closest sensing time to synchronization error history
            for i in range(0,data_in.az.size):
                for j in range(0,data_in.grg.size):
                    idx = np.argmin(np.abs(t - sensing_time[i,j]))
                    
                    # Divide by 2pi to get doppler frequency in Hz
                    sync_err[sat][i,j] = dphi_dt[idx]/(2*np.pi)
                
        # Convert to xarray Dataset and merge with burst
        # Sync err will be the same for both polarizations
        data = np.stack([np.stack([ sync_err['S1'],
                                    sync_err['HA'],
                                    sync_err['HB']],axis=2),
                        np.stack([  sync_err['S1'],
                                    sync_err['HA'],
                                    sync_err['HB']],axis=2)],
                        axis=3)
        
        sync_err_xr = xr.DataArray( data,
                                    dims=('az','grg','sat','pol'), 
                                    coords={
                                        "az": az,
                                        "grg": grg,
                                        "sat":['S1','HA','HB'],
                                        "pol":['m','M'],
                                    },
        )

        sync_err_xr = sync_err_xr.rename('ati_sync_err')
        sync_err_xr = sync_err_xr.to_dataset(promote_attrs=True)
        data_out    = xr.merge([data_in,sync_err_xr])

        return data_out

def tops_parameters(
    latitude: npt.ArrayLike,
    par_file_path: Path,
    burst_duration: float = BURST_DURATION,
    burst_overlap: float = BURST_OVERLAP,
) -> TOPSParameters:
    """Build TOPS burst geometry and timing parameters for a latitude track.

    Parameters
    ----------
    latitude : numpy.typing.ArrayLike
        Latitude samples along the processed track, in degrees.
    par_file_path : str or pathlib.Path
        Path to the mission configuration file.
    burst_duration : float, default=BURST_DURATION
        Duration of each burst in seconds.
    burst_overlap : float, default=BURST_OVERLAP
        Temporal overlap between adjacent bursts in seconds.

    Returns
    -------
    TOPSParameters
        Burst lengths, overlap, incidence angles, slant ranges, and timing
        values required by the TOPS acquisition model.

    The function derives ground speed and slant-range geometry from the orbit
    configuration and the supplied track latitudes.
    """
    par_data    = cfg.ConfigFile(par_file_path)
    swath       = d_swath_geo.SingleSwath(par_file=par_file_path, orb_type="sunsync")
    qgeo        = d_geo.QuickRadarGeometry(swath.Horb, degrees=False)
    # Local earth radius at near range over an entire orbit
    r_e         = linalg.norm(swath.xyz[swath.asc_idx[0] : swath.asc_idx[-1], 0], axis=1) 
    cs          = CubicSpline(swath.lats[swath.asc_idx[0] : swath.asc_idx[-1], 0], r_e)
    r_e         = cs(latitude)
    inc_near    = np.deg2rad(par_data.IWS.inc_near)
    inc_far     = np.deg2rad(par_data.IWS.inc_far)
    n           = np.sqrt(d_constants.gm_earth / swath.a**3)
    theta_l     = qgeo.inc_to_look(inc_near[0])
    beta        = inc_near[0] - theta_l
    v_g         = r_e * n * np.cos(beta)
    v_s         = np.linalg.norm(swath.v_ecef[swath.asc_idx[0] : swath.asc_idx[-1]], axis=1)
    cs          = CubicSpline(swath.lats[swath.asc_idx[0] : swath.asc_idx[-1], 0], v_s)
    v_s         = cs(latitude)
    v_r         = np.sqrt(v_s * v_g)
    mean_ground_rectilinear_v = np.mean(v_r)
    burst_length    = mean_ground_rectilinear_v * burst_duration
    overlap_length  = mean_ground_rectilinear_v * burst_overlap
    nr_of_bursts    = 8
    
    # Calculate slant range
    cs = CubicSpline(
        swath.lats[swath.asc_idx[0] : swath.asc_idx[-1], 0],
        swath.R[swath.asc_idx[0] : swath.asc_idx[-1], 0],
    )
    r_s = cs(latitude)
    
    return TOPSParameters(
        burst_length,
        overlap_length,
        burst_duration,
        burst_overlap,
        nr_of_bursts,
        inc_near,
        inc_far,
        r_s,
        par_data.IWS.burst_length,
    )


class TopsModel(stereoid.instrument.radar_model.RadarModel):
    @staticmethod
    def _nesz_field(nesz_data, field_name):
        """Return an NESZ-data field, accepting the legacy ``sigma02pow_tab`` name.

        Parameters
        ----------
        nesz_data : NESZdata
            Performance data.
        field_name : str
            Requested field name.

        Returns
        -------
        numpy.ndarray
            The requested field. ``sigma02pow_tab`` is returned for
            ``sigma02pow_tap`` when only the older spelling exists.
        """
        if field_name == "sigma02pow_tap" and not hasattr(nesz_data, field_name):
            return getattr(nesz_data, "sigma02pow_tab")
        return getattr(nesz_data, field_name)

    def _make_tops_nesz_interpolator(self, nesz_data, inc_v, field_name):
        """Build a 2-D interpolator of an NESZ field over burst time and incidence.

        Parameters
        ----------
        nesz_data : NESZdata
            Performance data with a ``t_in_burst`` axis.
        inc_v : numpy.ndarray
            Incidence-angle axis of the performance data.
        field_name : str
            Name of the NESZ-data field to interpolate.

        Returns
        -------
        scipy.interpolate.RegularGridInterpolator
            Linear interpolator that extrapolates outside the grid.
        """
        return RegularGridInterpolator(
            (nesz_data.t_in_burst, inc_v),
            self._nesz_field(nesz_data, field_name),
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

    def _set_tops_nesz_interpolators(self, sat_name, nesz_data, inc_v):
        """Attach burst-time-dependent NESZ interpolators for one satellite.

        Parameters
        ----------
        sat_name : str
            Satellite label used in the attribute names (``s1``, ``dual`` or
            ``ati``).
        nesz_data : NESZdata
            Performance data of that satellite.
        inc_v : numpy.ndarray
            Incidence-angle axis in the units used by the model.

        Sets attributes named ``inc2<sat_name>_<field>`` for the NESZ, noise and
        signal-power fields, overriding the 1-D interpolators of ``RadarModel``.
        """
        field_names = (
            "nesz",
            "nesz_tap",
            "noise",
            "noise_tap",
            "sigma02pow",
            "sigma02pow_tap",
        )
        for field_name in field_names:
            interpolator = self._make_tops_nesz_interpolator(
                nesz_data,
                inc_v,
                field_name,
            )
            setattr(self, f"inc2{sat_name}_{field_name}", interpolator)
            if field_name == "sigma02pow_tap":
                setattr(self, f"inc2{sat_name}_sigma02pow_tab", interpolator)

    def __init__(
        self,
        t_in_bs: Union[float, npt.ArrayLike],
        posting: float,
        *args,
        **kwargs,
    ):
        """
        Implements a Terrain Observation by Progressive Scans (TOPS) multistatic radar model.

        Parameters
        ----------
        t_in_bs : Union[float, npt.ArrayLike]
            The zero-Doppler time within the burst [s].
        posting : float
            The posting of the data [m]. This is the resolution cell
            spacing of the data which can be different from the
            product resolution due to resampling.
        The rest of the arguments are the same as RadarModel.
        """
        self.t_in_bs = t_in_bs
        self.posting = posting
        super().__init__(*args, **kwargs)
        # Let's overload the NESZ interpolators to make them 2-dimensional
        s1_inc_v = self.s1_nesz.inc_v
        dual_inc_v = self.dual_nesz.inc_v
        ati_inc_v = self.ati_nesz.inc_v
        if not self.degrees:
            s1_inc_v = np.deg2rad(s1_inc_v)
            dual_inc_v = np.deg2rad(dual_inc_v)
            ati_inc_v = np.deg2rad(ati_inc_v)
        self._set_tops_nesz_interpolators("s1", self.s1_nesz, s1_inc_v)
        self._set_tops_nesz_interpolators("dual", self.dual_nesz, dual_inc_v)
        self._set_tops_nesz_interpolators("ati", self.ati_nesz, ati_inc_v)


    def update_burst_geometry(
        self,
        t_in_bs: Union[float, npt.ArrayLike],
        posting: float,
        obs_geo: ObsGeo,
    ):
        """Update the model for a new burst without rebuilding it.

        Parameters
        ----------
        t_in_bs : float or array_like
            Zero-Doppler time within the burst in seconds.
        posting : float
            Sample posting of the burst in metres.
        obs_geo : ObsGeo
            Observation geometry of the burst.
        """
        self.t_in_bs = t_in_bs
        self.posting = posting
        self.obs_geo = obs_geo
    
    def inc2sigma02pow_perturbed(self, t_new, inc_new):
        nrcs2pow_nom = self.inc2s1_sigma02pow((t_new, inc_new))
        nrcs2pow_pert_s1 = nrcs2pow_nom * self.s1_gain_err_fact_tx * self.s1_gain_err_fact_rx
        nrcs2pow_nom = self.inc2dual_sigma02pow((t_new, inc_new))
        nrcs2pow_pert_a = nrcs2pow_nom * self.s1_gain_err_fact_tx * self.hrmny_a_gain_err_fact_rx
        nrcs2pow_pert_b = nrcs2pow_nom * self.s1_gain_err_fact_tx * self.hrmny_b_gain_err_fact_rx
        return nrcs2pow_pert_s1, nrcs2pow_pert_a, nrcs2pow_pert_b
    
    def sigma_nrcs(self, nrcs_v, go_to_pow=True):
        """
        Compute NRCS uncertainty based on system noise and speckle.
        Currently does not take imperfect knowledge of the NESZ into account. 

        Parameters
        ----------
        nrcs_v : ndarray
            NRCS values, last dimension should have two or three elements,
            corresonding to the Sentinel-1 and one or two companions.
        go_to_pow: Bool
            adds noise at intensity level, before pattern correction

        Returns
        -------
        ndarray
            NRCS measurement uncertainties, with same dimensions as nrcs_v.
        """
        t_new, inc_new  = np.meshgrid(self.t_in_bs, self.obs_geo.inc_m, indexing="ij", sparse=True)
        nesz_hrmny      = 10 ** (self.inc2dual_nesz((t_new, inc_new)) / 10)
        nesz_S1         = 10 ** (self.inc2s1_nesz((t_new, inc_new)) / 10)
        noise_hrmny     = self.inc2dual_noise((t_new, inc_new))
        noise_S1        = self.inc2s1_noise((t_new, inc_new))
        sigma02pow_hrmny = self.inc2dual_sigma02pow((t_new, inc_new))
        sigma02pow_S1    = self.inc2s1_sigma02pow((t_new, inc_new))
        (
            sigma02pow_pert_S1,
            sigma02pow_pert_hrmny_a,
            sigma02pow_pert_hrmny_b,
        ) = self.inc2sigma02pow_perturbed(t_new, inc_new)
        if nrcs_v.ndim == 4:
            # In this case the nrcs has n_az x n_grg x n_sat x pol dimensions, so
            # stack the neszs of S-1 and the companions and add a singleton
            # dimension to broadcast over the polarisations.
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
            noises = np.stack((noise_S1, noise_hrmny, noise_hrmny), axis=-1)
            sigma02pows = np.stack(
                (sigma02pow_S1, sigma02pow_hrmny, sigma02pow_hrmny),
                axis=-1,
            )
            sigma02pows_pert = np.stack(
                (
                    sigma02pow_pert_S1,
                    sigma02pow_pert_hrmny_a,
                    sigma02pow_pert_hrmny_b,
                ),
                axis=-1,
            )
            
            neszs = neszs[..., np.newaxis]
            noises = noises[..., np.newaxis]
            sigma02pows = sigma02pows[..., np.newaxis]
            sigma02pows_pert = sigma02pows_pert[..., np.newaxis]
        elif (nrcs_v.shape[-1] == 2) and (nrcs_v.ndim <= 3):
            neszs = np.stack((nesz_S1, nesz_hrmny), axis=-1)
            noises = np.stack((noise_S1, noise_hrmny), axis=-1)
            sigma02pows = np.stack((sigma02pow_S1, sigma02pow_hrmny), axis=-1)
            sigma02pows_pert = np.stack(
                (sigma02pow_pert_S1, sigma02pow_pert_hrmny_a),
                axis=-1,
            )
        else:
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
            noises = np.stack((noise_S1, noise_hrmny, noise_hrmny), axis=-1)
            sigma02pows = np.stack(
                (sigma02pow_S1, sigma02pow_hrmny, sigma02pow_hrmny),
                axis=-1,
            )
            sigma02pows_pert = np.stack(
                (
                    sigma02pow_pert_S1,
                    sigma02pow_pert_hrmny_a,
                    sigma02pow_pert_hrmny_b,
                ),
                axis=-1,
            )
        
        # Multilooking
        n_looks     = self.posting**2 / self.az_res / self.grg_res

        # Noise and speckle model
        # sigma_nrcs = overall uncertainty in the NRCS measurement
        # Does not include uncertainty in NESZ determination
        sigma_nrcs  = (nrcs_v.values + neszs)/np.sqrt(n_looks)
        if go_to_pow:
            # something cool
            pow = nrcs_v.values * sigma02pows + noises 
            sigma_pow = pow/np.sqrt(n_looks)
            pow_noisy = pow + sigma_pow * np.random.normal(0,1,nrcs_v.shape)
            pow_est = pow_noisy - noises
            nrcs_noisy = pow_est / sigma02pows_pert
        else:
            nrcs_noisy  = nrcs_v.values + neszs + sigma_nrcs * np.random.normal(0,1,nrcs_v.shape)
            # "Denoising": in real life you would need to estimate the noise levels
            nrcs_noisy  = nrcs_noisy - neszs

        return sigma_nrcs, neszs, nrcs_noisy

    
    def sigma_nrcs_old(self, nrcs_v):
        """
        Compute SNR driven NRCS uncertainty.

        Parameters
        ----------
        nrcs_v : ndarray
            NRCS values, last dimension should have two or three elements,
            corresonding to the Sentinel-1 and one or two companions.

        Returns
        -------
        ndarray
            NRCS measurement uncertainties, with same dimensions as nrcs_v.
        """
        t_new, inc_new = np.meshgrid(self.t_in_bs, self.obs_geo.inc_m, indexing="ij", sparse=True)
        nesz_hrmny = 10 ** (self.inc2dual_nesz((t_new, inc_new)) / 10)
        nesz_S1 = 10 ** (self.inc2s1_nesz((t_new, inc_new)) / 10)
        
        # RegularGridInterpolator always returns an array, so the check on the
        # type of nesz_harmony is no longer needed.
        if (nrcs_v.shape[-1] == 2) and (nrcs_v.ndim <= 3):
            neszs = np.stack((nesz_S1, nesz_hrmny), axis=-1)
        elif (nrcs_v.shape[-1] == 2) and (nrcs_v.ndim == 4):
            # In this case the nrcs has n_az x n_grg x n_sat x pol dimensions, so
            # stack the neszs of S-1 and the companions and add a singleton
            # dimension to broadcast over the polarisations.
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
            neszs = neszs[..., np.newaxis]
        else:
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
        
        snrs = nrcs_v / neszs
        n_looks = self.posting**2 / self.az_res / self.grg_res
        alpha_p = np.sqrt(1 / n_looks * ((1 + 1 / snrs) ** 2 + 1 / snrs**2))
        sigma_nrcs = alpha_p * nrcs_v
        return sigma_nrcs.to_numpy(), neszs
    
    def tops_dop_error(self, burst, aasr, obsgeo, par):
        """Estimate Doppler uncertainty for a TOPS burst.

        Parameters
        ----------
        burst : xarray.Dataset
            Burst data with ``nrcs`` and ``inc`` on ``(az, grg, sat, pol)``.
        aasr : object
            Azimuth-ambiguity data with ``inc_v`` and ``aasr_par`` attributes.
        obsgeo : ObsGeoTrio or ObsGeo
            Observation geometries used to compute the ATI time lag. With an
            ``ObsGeoTrio``, HA uses ``concordia`` and HB uses ``discordia``. A single
            ``ObsGeo`` is used for both companions.
        par : drama.io.cfg.ConfigFile
            Settings providing ``b_ati``, ``mode``, ``f0``, ``az_res``, ``grg_res``
            and ``mission_config_file``.

        Returns
        -------
        coh : numpy.ndarray
            ATI coherence on ``(az, grg, sat, pol)``; zero for Sentinel-1.
        std_dop : numpy.ndarray
            Doppler standard deviation in hertz on ``(az, grg, sat, pol)``.
        tau_ati : numpy.ndarray
            ATI time lag in seconds on ``(grg, sat)``.

        Sentinel-1 uses the Doppler-centroid-anomaly performance model. For the
        companions, coherence is the product of SNR, azimuth-ambiguity and system
        coherence, and is converted to an ATI phase and then a Doppler uncertainty.
        The SNR uses the NESZ of a single ATI phase centre (``inc2ati_nesz``), evaluated
        at ``self.t_in_bs``, since the interferogram is formed between the two phase
        centres. The S1 path uses ``self.s1_nesz`` through ``DCAPerf``.

        The bistatic geometry tables (ATI lag) and the performance files (AASR) are
        indexed by the transmitter (S1) incidence, which labels the ground point, so
        they are evaluated at the S1 incidence for all satellites, not at the
        bistatic incidence of the companions.
        """
        
        ati_b           = getattr(par,'b_ati')
        mode            = getattr(par,'mode')
        f0              = getattr(par,'f0')
        az_res          = getattr(par,'az_res')
        grg_res         = getattr(par,'grg_res')
        sys_cfg_file    = getattr(par,'mission_config_file')
        sys_cfg         = cfg.ConfigFile(sys_cfg_file)
        modecfg         = SARModeFromCfg(sys_cfg,mode)
        posting         = (burst.az[1]-burst.az[0]).to_numpy()
        sys_coh         = 0.98 #FIXME: this number should be justified
    
        modefromconf = mode_from_conf(sys_cfg, mode)
        PRFs = modefromconf[1]

        # Incidence angles. Geometry and performance tables are indexed by the S1 incidence.
        incidence = burst.inc
        inc_s1    = incidence.sel(sat='S1').to_numpy()                          # n_grg [rad]

        # Companion geometry per satellite (HA: concordia, HB: discordia)
        if hasattr(obsgeo, 'concordia'):
            geos = {'HA': obsgeo.concordia, 'HB': obsgeo.discordia}
            geo_default = obsgeo.concordia
        else:
            geos = {}
            geo_default = obsgeo

        # Get ATI parameters at the S1 incidence
        tau_ati = np.zeros((inc_s1.size, burst.sizes['sat']))
        for i, sat in enumerate(burst.sat.values):
            geo     = geos.get(str(sat), geo_default)
            atipar  = geo.swth_geo.bati2insarpar(inc_s1, f0=f0, ascending=geo.ascending)
            tau_ati[:, i] = np.abs(ati_b * np.asarray(atipar["dtdb"], dtype=float))

        # S1 incidences outside the geometry table give NaN. tau_ati is close to linear
        # in ground range, so extrapolate it from the valid samples.
        for i in range(tau_ati.shape[1]):
            mask = ~np.isnan(tau_ati[:, i])
            if mask.all():
                continue
            if mask.sum() < 2:
                raise ValueError("ATI time lag of %s is undefined: S1 incidence %.1f-%.1f deg is "
                                 "outside the geometry table" % (burst.sat.values[i],
                                 np.degrees(inc_s1.min()), np.degrees(inc_s1.max())))
            x = np.arange(tau_ati.shape[0])
            f = interp1d(x[mask], tau_ati[mask, i], kind="linear", fill_value="extrapolate")
            tau_ati[:, i] = f(x)
                
        # Determine (loss of) coherence over the swath and dca/ati performance
        # Ambiguity orders, in the order of the last dimension of aasr.aasr_par
        n_amb   = aasr.aasr_par.shape[-1]
        k_v     = np.concatenate((np.arange(-n_amb // 2, 0), np.arange(1, n_amb // 2 + 1)))
        coh     = np.zeros_like(burst.nrcs)
        std_dop = np.zeros_like(burst.nrcs)
        n_az    = burst.sizes['az']
        n_looks = posting**2 / az_res / grg_res

        # The PRF is set by the Sentinel-1 sub-swath, so select it with the S1 incidence
        # (in degrees). Points outside all sub-swaths get the nearest sub-swath.
        inc_s1_deg = np.degrees(inc_s1)
        swath      = modecfg.inc2swath(inc_s1_deg, degree=True)
        outside    = swath == 0
        if np.any(outside):
            swath_mid       = modecfg.incs.mean(axis=1)
            swath[outside]  = np.argmin(np.abs(inc_s1_deg[outside, np.newaxis] - swath_mid), axis=1) + 1
        prfs = PRFs[swath - 1]                                                  # n_grg

        # Time in burst of each azimuth line, to evaluate the AASR along the burst
        t_in_bs = np.atleast_1d(np.asarray(self.t_in_bs, dtype=float))
        if t_in_bs.size == 1:
            t_in_bs = np.full(n_az, t_in_bs[0])
        if t_in_bs.size != n_az:
            raise ValueError("t_in_bs has %d elements, but the burst has %d azimuth lines"
                             % (t_in_bs.size, n_az))
        # AASR per ambiguity on (t_in_burst, inc_v [deg]), clipped to the grid (no extrapolation)
        aasr_interp = RegularGridInterpolator((aasr.t_in_burst, aasr.inc_v), aasr.aasr_par,
                                              method="linear")
        t_q = np.clip(t_in_bs, aasr.t_in_burst[0], aasr.t_in_burst[-1])

        # NESZ of a single ATI phase centre (individual phase centre receiver), at the
        # S1 incidence. The ATI interferogram is formed between the two phase centres,
        # so this, not the combined (dual) NESZ, sets the noise decorrelation.
        inc_nesz         = inc_s1_deg if self.degrees else inc_s1
        t_n, i_n         = np.meshgrid(t_in_bs, inc_nesz, indexing="ij")
        nesz_ati         = 10 ** (self.inc2ati_nesz((t_n, i_n)) / 10)            # n_az x n_grg
        sidx = 0

        for sat in burst.sat:
            incs = incidence.sel(sat=sat).to_numpy()
            pidx = 0

            # Do DCA performance for S1
            if sat == 'S1':

                self.s1_dca_perf = DCAPerf(
                    self.s1_nesz,
                    self.b_ati,
                    posting,
                    f0=f0,
                    az_res=self.az_res,
                    grg_res=self.grg_res,
                    tx_name=self.txname,
                    rx_name=self.txname,
                )
            
                for pol in burst.pol:
                    nrcs_ = np.abs(burst.nrcs.sel(sat=sat,pol=pol).to_numpy())
                    std_dop[:,:,sidx,pidx] = self.s1_dca_perf.sigma_dop(incs*180/np.pi, 10*np.log10(nrcs_))
                    pidx += 1
                    
                sidx += 1

            # Do ATI performance for HA/B
            else:
                # Decorrelation due to azimuth ambiguities: the k-th ambiguity is shifted
                # by k*PRF in Doppler, so its ATI phase differs by 2*pi*k*PRF*tau_ati.
                # The AASR is tabulated against the S1 incidence.
                inc_q    = np.clip(inc_s1_deg, aasr.inc_v[0], aasr.inc_v[-1])
                t_g, i_g = np.meshgrid(t_q, inc_q, indexing="ij")
                aasr_par = aasr_interp((t_g, i_g))                              # n_az x n_grg x n_amb
                phase    = 2 * np.pi * k_v * (prfs * tau_ati[:, sidx])[:, np.newaxis]  # n_grg x n_amb
                coh_a    = (np.abs(1 + np.sum(aasr_par * np.exp(1j * phase), axis=-1))
                            / (1 + np.sum(aasr_par, axis=-1)))                   # n_az x n_grg

                for pol in burst.pol:
                    nrcs_ = np.abs(burst.nrcs.sel(sat=sat,pol=pol).to_numpy())

                    # Decorrelation due to noise. The single-look SNR sets the coherence;
                    # multilooking only enters the phase variance below.
                    snr     = nrcs_ / np.broadcast_to(nesz_ati, nrcs_.shape)
                    coh_snr = np.abs(1 / (1 + 1/snr))

                    # Overall coherence and ATI phase uncertainty
                    # FIXME: include RASR
                    coh[:,:,sidx,pidx]  = coh_snr * sys_coh * coh_a
                    std_phi_ati         = np.sqrt((1. - coh[:,:,sidx,pidx] ** 2.) / (2. * n_looks * coh[:,:,sidx,pidx] ** 2.))

                    # Overall Doppler uncertainty
                    std_dop[:,:,sidx,pidx] =  std_phi_ati / (2 * np.pi * tau_ati[:, sidx])
            
                    pidx += 1
                sidx += 1
    
        # Convert uncertainty in Doppler to velocity  
        # stdv_d = stdv_dop*3e8/f0/2

        return coh, std_dop, tau_ati

def plot_bursts(bursts,sat='S1',pol='M',vlim=[-36,-30]):
       
    fig, axs = plt.subplots(len(bursts), 1, figsize=(5, 10), dpi=100, sharex=True)
    
    centers = []
    for ax, burst in zip(axs, bursts):
        im = ax.pcolormesh(
            (burst.sel(sat=sat, pol=pol).grg-bursts[-1].sel(sat=sat, pol=pol).grg[0]) / 1000,
            (burst.sel(sat=sat, pol=pol).az-bursts[-1].sel(sat=sat, pol=pol).az[0]) / 1000,
            10*np.log10(burst.sel(sat=sat, pol=pol).nrcs),
            # burst.sel(sat=sat, pol=pol).dop,
            cmap="bone",
            # cmap="RdBu",
            vmin=vlim[0],
            vmax=vlim[1],
        )
        az_km = (burst.sel(sat=sat, pol=pol).az-bursts[-1].sel(sat=sat, pol=pol).az[0]) / 1000
        center = np.round(float(az_km.min() + (az_km.max() - az_km.min()) / 2))
        centers.append(center)
    
    # Apply ticks: one per burst in the center
    for ax, center in zip(axs, centers):
        ax.set_yticks([center])
        
    fig.colorbar(im, ax=axs.ravel().tolist(), label="NRCS (dB)",fraction=0.046)
    # fig.colorbar(im, ax=axs.ravel().tolist(), label="Doppler (Hz)",fraction=0.046)
    axs[-1].set_xlabel("Ground range (km)")
    idx = np.round(len(bursts)/2).astype(int)-1
    axs[idx].set_ylabel("Azimuth (km)")
    # fig.suptitle('Bursts from IW'+f'{bursts[0].subswath_number}')

def plot_subswaths(subswaths):
    fig, axs = plt.subplots(len(subswaths), 1, figsize=(6, 10), dpi=100, sharex=True)
    for ax, subswath in zip(axs, subswaths):
        im = ax.pcolormesh(
            subswath.sel(sat="S1", pol="m").grg / 1000,
            subswath.sel(sat="S1", pol="m").az / 1000,
            10*np.log10(subswath.sel(sat="S1", pol="m").nrcs),
            cmap="bone",
            vmin=-38,
            vmax=-30,
        )
    fig.colorbar(im, ax=axs.ravel().tolist(), label="NRCS [dB]")
    axs[-1].set_xlabel("Ground range / km")
    axs[-1].set_ylabel("Azimuth / km")
    fig.suptitle("Subswaths")
