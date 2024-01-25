from dataclasses import dataclass
from typing import Union
from pathlib import Path

import drama.constants as d_constants
import drama.geo.geometry as d_geo
import drama.geo.swath_geo as d_swath_geo
import drama.io.cfg as cfg
import numpy as np
import numpy.typing as npt
import scipy.linalg as linalg
from scipy.interpolate import CubicSpline, RegularGridInterpolator
import xarray as xr

import stereoid.oceans.radar_model
import stereoid.utils.config as st_config

BURST_DURATION = 2.75  # focus burst length in seconds
BURST_OVERLAP = 0.22  # in seconds
SLC_AZ_SAMPLING = 2.05e-3  # in seconds
SLC_NR_DEMARC_LINES = 20


@dataclass(frozen=True)
class TOPSParameters:
    """A class to store the TOPS burst parameters"""

    burst_length: float
    overlap_length: float
    burst_duration: float
    overlap_duration: float
    nr_of_bursts: int

    def acq_az_length(self) -> float:
        return (
            self.nr_of_bursts * self.burst_length
            - (self.nr_of_bursts - 1) * self.overlap_length
        )

    def mean_ground_rectilinear_v(self) -> float:
        return self.burst_length / self.burst_duration


class TOPSAcquisitions:
    """A class to implement functionality related to extracting and
    mosaicking TOPS bursts."""

    def __init__(
        self,
        parameters: TOPSParameters,
        az_start: float,
        az_sampling: float = SLC_AZ_SAMPLING,
        nr_demarc_lines: int = SLC_NR_DEMARC_LINES,
    ):
        self.parameters = parameters
        self.az_start = az_start
        self.az_sampling = az_sampling
        self.nr_demarc_lines = nr_demarc_lines

    def get_burst(self, subswath: xr.Dataset, burst_nr: int) -> xr.Dataset:
        burst_length = self.parameters.burst_length
        overlap_length = self.parameters.overlap_length
        burst_beginning = self.az_start + (
            (burst_nr - 1) * (burst_length - overlap_length)
        )
        burst_end = self.az_start + (
            burst_nr * burst_length - (burst_nr - 1) * overlap_length
        )
        burst = subswath.sel(az=slice(burst_beginning, burst_end))
        demarc_interval = self.az_sampling * self.nr_demarc_lines
        mean_ground_rectilinear_v = self.parameters.mean_ground_rectilinear_v()
        demarc_length = demarc_interval * mean_ground_rectilinear_v
        mask_beginning = burst.az < (burst.az.min() + demarc_length)
        mask_end = burst.az > (burst.az.max() - demarc_length)
        mask_demarc = np.logical_or(mask_beginning, mask_end)

        burst_duration, burst_overlap = (
            self.parameters.burst_duration,
            self.parameters.overlap_duration,
        )
        burst_beginning_zdt = (burst_nr - 1) * (burst_duration - burst_overlap)
        burst_end_zdt = burst_nr * burst_duration - (burst_nr - 1) * burst_overlap
        zero_doppler_time = np.linspace(
            burst_beginning_zdt, burst_end_zdt, burst.az.shape[0]
        )
        burst = burst.assign_coords(azimuth_time=("az", zero_doppler_time))
        burst = burst.assign_attrs(azimuth_overlap_length=overlap_length)
        burst["nrcs"] = burst.nrcs.where(~mask_demarc, np.nan)
        burst = burst.assign(mask_demarc=mask_demarc)
        return burst


def tops_parameters(
    latitude: npt.ArrayLike,
    user_cfg_path: Path,
    par_file_name: Union[str, Path],
    burst_duration: float = BURST_DURATION,
    burst_overlap: float = BURST_OVERLAP,
) -> TOPSParameters:
    """
    Create the TOPS parameters for the track defiend by the parameter file.

    Parameters
    ----------
    user_cfg_path : Union[str, Path]
        The path to the user config file.
    par_file_name : Union[float, npt.ArrayLike]
        The path to the parameter file.
    """
    paths = st_config.parse(user_cfg_path, section="Paths")
    parfile = paths["par"] / par_file_name
    par_data = cfg.ConfigFile(parfile)
    swath = d_swath_geo.SingleSwath(par_file=parfile, orb_type="sunsync")
    qgeo = d_geo.QuickRadarGeometry(swath.Horb, degrees=True)
    r_e = linalg.norm(
        swath.xyz[swath.asc_idx[0] : swath.asc_idx[-1], 0], axis=1
    )  # Local earth radius at near range over an entire orbit
    cs = CubicSpline(swath.lats[swath.asc_idx[0] : swath.asc_idx[-1], 0], r_e)
    r_e = cs(latitude)
    inc_near = par_data.IWS.inc_near
    # inc_far = par_data.IWS.inc_far
    n = np.sqrt(d_constants.gm_earth / swath.a**3)
    theta_l = qgeo.inc_to_look(inc_near[0])
    beta = inc_near[0] - theta_l
    v_g = r_e * n * np.cos(np.deg2rad(beta))
    v_s = np.linalg.norm(swath.v_ecef[swath.asc_idx[0] : swath.asc_idx[-1]], axis=1)
    cs = CubicSpline(swath.lats[swath.asc_idx[0] : swath.asc_idx[-1], 0], v_s)
    v_s = cs(latitude)
    v_r = np.sqrt(v_s * v_g)
    mean_ground_rectilinear_v = np.mean(v_r)
    burst_length = mean_ground_rectilinear_v * burst_duration
    overlap_length = mean_ground_rectilinear_v * burst_overlap
    nr_of_bursts = 8
    az_length = nr_of_bursts * burst_length - (nr_of_bursts - 1) * overlap_length
    az_start = 100e3
    return TOPSParameters(
        burst_length, overlap_length, burst_duration, burst_overlap, nr_of_bursts
    )


class TopsModel(stereoid.oceans.radar_model.RadarModel):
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
        self.inc2s1_nesz = RegularGridInterpolator(
            (self.s1_nesz.t_in_burst, s1_inc_v),
            self.s1_nesz.nesz,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        self.inc2dual_nesz = RegularGridInterpolator(
            (self.dual_nesz.t_in_burst, dual_inc_v),
            self.dual_nesz.nesz,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )
        self.inc2ati_nesz = RegularGridInterpolator(
            (self.ati_nesz.t_in_burst, ati_inc_v),
            self.ati_nesz.nesz,
            method="linear",
            bounds_error=False,
            fill_value=None,
        )

    def sigma_nrcs(self, nrcs_v):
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
        t_new, inc_new = np.meshgrid(
            self.t_in_bs, self.obs_geo.inc_m, indexing="ij", sparse=True
        )
        nesz_hrmny = 10 ** (self.inc2dual_nesz((t_new, inc_new)) / 10)
        nesz_S1 = 10 ** (self.inc2s1_nesz((t_new, inc_new)) / 10)
        # RegularGridInterpolator always returns an array, so the check on the
        # type of nesz_harmony is no longer needed.
        if (nrcs_v.shape[-1] == 2) and (nrcs_v.ndim <= 3):
            neszs = np.stack((nesz_S1, nesz_hrmny), axis=-1)
        elif (nrcs_v.shape[-1] == 2) and (nrcs_v.ndim == 4):
            # In this case the nrcs has n_az x n_rg x n_sat x pol dimensions, so
            # stack the neszs of S-1 and the companions and add a singleton
            # dimension to broadcast over the polarisations.
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
            neszs = neszs[..., np.newaxis]
        else:
            neszs = np.stack((nesz_S1, nesz_hrmny, nesz_hrmny), axis=-1)
        snrs = nrcs_v / neszs
        n_looks = self.prod_res**2 / self.az_res / self.grg_res
        alpha_p = np.sqrt(1 / n_looks * ((1 + 1 / snrs) ** 2 + 1 / snrs**2))
        sigma_nrcs = alpha_p * nrcs_v
        return sigma_nrcs
