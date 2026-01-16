import os
import numpy as np
from typing import Optional, Tuple

import xarray as xr
# from numba import njit
from drama import constants as cnst
import drama.utils as drtls
import matplotlib.pyplot as plt

import stereoid.utils.tools as tools
from stereoid.oceans.forward_model import ind_clip
from stereoid.oceans.forward_models.RIM_constants import constants as co
from stereoid.oceans.waves.wave_spectra import tuning_param_wb
from stereoid.oceans.waves.wave_spectra import elfouhaily
from stereoid.oceans.forward_models.backscatter import scattering_coeff

__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

# %% RetrievalModel class
G = 9.81
X_0 = 22E3


class RetrievalModel(object):
    def __init__(self, 
                 fwd_model, 
                 obs_geo_a, 
                 obs_geo_b,
                 grid_spacing: Optional[float] = 1e3,
                 wave_doppler_corr_length: Optional[float] = 20e3,
                 cartesian: Optional[bool] = True,
                 progress_bar: Optional[bool] = True,
                 f0=5.405e9):
        self.progress_bar = progress_bar
        self.f0 = f0
        self.fwdm = fwd_model
        self.obs_geo_a = obs_geo_a
        self.obs_geo_b = obs_geo_b
        self.cartesian = cartesian
        # Set inc to smallest in LUT
        self.incm = 0
        self.incb = 0
        # Set wave age to the mean value in LUT
        self.waveage = self.fwdm.waveagev
        self.stereo = self.fwdm.stereo
        # read from obs_geo
        self.__inc_m = self.obs_geo_a.inc_m
        if self.obs_geo_a.degrees:
            self.__inc_m_d = self.__inc_m
        else:
            self.__inc_m_d = np.degrees(self.__inc_m)
        self.incm_ind = ind_clip(np.round((self.__inc_m_d - self.fwdm.inc_min)/ self.fwdm.inc_step).astype(int),
                                 self.fwdm.incv.size)
        self.__inc_b = self.obs_geo_a.inc_b
        self.__inc_b_a = self.obs_geo_a.inc_b
        self.__inc_b_b = self.obs_geo_b.inc_b
        # The following is to work with a monostatic equivalent,
        # which should be phased out
        self.__incb_eq = (self.__inc_b + self.__inc_m) / 2
        self.incb_ind = ind_clip(np.round((self.__incb_eq - self.fwdm.inc_min)/ self.fwdm.inc_step).astype(int), self.fwdm.incv.size)
        self.__bist_ang_az = self.obs_geo_a.bist_ang
        self.__inc_b_a = self.obs_geo_a.inc_b
        self.__inc_b_b = self.obs_geo_b.inc_b
        if type(self.__bist_ang_az) == np.ndarray:
            self.bist_wdir_indoff = (np.round(self.__bist_ang_az / 2 / self.fwdm.wdir_step)).astype(int)
        else:
            self.bist_wdir_indoff = int(np.round(self.__bist_ang_az / 2 / self.fwdm.wdir_step))
        self.luts_ready = False
        self.grid_spacing = grid_spacing
        self.wave_doppler_corr_length = wave_doppler_corr_length

    def check_obs_geo(self):
        uptodate = (np.all(self.obs_geo_a.inc_m == self.__inc_m) and
                    np.all(self.obs_geo_a.inc_b == self.__inc_b) and
                    np.all(self.obs_geo_a.bist_ang == self.__bist_ang_az))
        if uptodate:
            return True
        else:
            self.__inc_m = self.obs_geo_a.inc_m
            # self.incm_ind = np.abs(self.fwdm.incv - self.__inc_m).argmin()
            self.incm_ind = ind_clip(np.round((self.__inc_m - self.fwdm.inc_min)/ self.fwdm.inc_step).astype(int), 
            self.fwdm.incv.size)
            self.__inc_b = self.obs_geo_a.inc_b
            self.__inc_b_a = self.obs_geo_a.inc_b
            self.__inc_b_b = self.obs_geo_b.inc_b
            self.__incb_eq = (self.__inc_b + self.__inc_m) / 2
            self.incb_ind = np.abs(self.fwdm.incv - self.__incb_eq).argmin()
            self.__bist_ang_az = self.obs_geo_a.bist_ang
            self.__bist_ang_az_a = self.obs_geo_a.bist_ang
            self.__bist_ang_az_b = self.obs_geo_b.bist_ang
            self.bist_wdir_indoff = int(np.round(self.__bist_ang_az / 2
                                                 / self.fwdm.wdir_step))
            self.luts_ready = False
            return False

    @property
    def waveage(self):
        return self.__waveage

    @waveage.setter
    def waveage(self, waveage):
        self.__waveage = waveage
        try:
            _diff = self.fwdm.isv_waveagev - waveage
            self.isv_waveage_ind = np.abs(_diff).argmin()
        except:
            print("No ISV data")
        self.luts_ready = False

    def prepare_luts(self):
        
        # LUTs have the following indices:
        #   0: w_u 
        #   1: w_v 
        #   2: incidence 
        #   3: iwa
        #   4: sat
        #   5: pol
        
        order = ['w_v','w_u','incidence','iwa','sat','pol']

        nrcs_lut       = self.fwdm.nrcs_crt.transpose(*order)
        dca_lut        = self.fwdm.dca_crt.transpose(*order)
        imacs_lut      = self.fwdm.imacs_crt.transpose(*order)
        cut_off_lut    = self.fwdm.cut_off_crt.transpose(*order)

        # Make sure everything is sorted in the correct order
        nrcs_lut       = tools.sort_dataset(nrcs_lut)
        dca_lut        = tools.sort_dataset(dca_lut)
        imacs_lut      = tools.sort_dataset(imacs_lut)
        cut_off_lut    = tools.sort_dataset(cut_off_lut)
        
        # Convert to numpy
        self.nrcs_lut       = nrcs_lut
        self.dca_lut        = dca_lut
        self.imacs_lut      = imacs_lut
        self.cut_off_lut    = cut_off_lut

        self.luts_ready = True

    def retrieval_2(self, 
                    nrcs_v: np.ndarray,
                    # dop_v: np.ndarray, 
                    imacs_v: np.ndarray, 
                    cut_off_v: np.ndarray,
                    sigma_nrcs_db: np.ndarray,
                    sigma_imacs: float,
                    sigma_dir0: float,
                    pol: str,
                    dir0: np.ndarray,
                    norm0: np.ndarray,
                    sigma_norm0: float,
                    weight_nrcs: np.ndarray,
                    weight_imacs: np.ndarray,
                    window: str):
                    # dual_pol: bool):
          
        return self.__retr_l2_cart( 
            nrcs_v,
            # dop_v, 
            imacs_v, 
            cut_off_v,
            dir0,
            norm0, 
            sigma_nrcs_db,
            sigma_imacs, 
            sigma_dir0, 
            sigma_norm0=sigma_norm0,
            weight_nrcs=weight_nrcs,
            weight_imacs=weight_imacs,
            window=window, 
            pol=pol)
            # dual_pol=dual_pol)
        

    def __retr_l2_cart(
            self, 
            nrcs: np.ndarray,
            # dop: np.ndarray, 
            imacs: np.ndarray, 
            cut_off: np.ndarray,
            dir0d: np.ndarray,
            norm0: np.ndarray,  
            sigma_nrcs_db: np.ndarray,
            sigma_imacs: float,
            sigma_dir0: float,
            sigma_norm0: float,
            weight_nrcs: np.ndarray,
            weight_imacs: np.ndarray,
            window: str,
            pol: str):
            # dual_pol: bool):
        
        """

        Parameters
        ----------
        nrcs: np.ndarray, 
        imacs: np.ndarray, 
        cut_off: np.ndarray,
        dir0: np.ndarray,
        norm0: np.ndarray,  
        sigma_nrcs_db: float,
        sigma_imacs: float,
        sigma_dir0: float,
        sigma_norm0: float,
        weight_nrcs: np.ndarray,
        weight_imacs: np.ndarray,
        window: str,
        pol_ind: int

        Returns
        -------

        """
        # Read LUT data
        if not (self.check_obs_geo() and self.luts_ready):
            self.prepare_luts()

        shp_in = nrcs.shape
        
        if dir0d is not None:
            dir0 = np.radians(dir0d)
        else:
            dir0 = None
        
        if nrcs.ndim > 1:
            
            # Take care of NaNs
            n_lut = xr.where(np.isnan(self.nrcs_lut), 1e3, self.nrcs_lut)
            d_lut = xr.where(np.isnan(self.dca_lut), 1e3, self.dca_lut)
            i_lut = xr.where(np.isnan(self.imacs_lut), 1e3, self.imacs_lut)
            c_lut = xr.where(np.isnan(self.cut_off_lut), 1e3, self.cut_off_lut)
            # inc_ind = self.incm_ind_lr + np.zeros_like(nrcs[..., 0, 0]).astype(int)
            inc_ind = self.incm_ind_lr + np.zeros_like(nrcs[..., 0]).astype(int)
            inc_ind = inc_ind.flatten()

            # retrieve wind vectors, wave-Dopplers and output cost functions
            # _res = self.__ret_l2_cart_loop(
            #     nrcs,
            #     dop, 
            #     imacs, 
            #     cut_off,
            #     sigma_nrcs_db, 
            #     weight_nrcs,
            #     sigma_imacs, 
            #     weight_imacs,
            #     pol, 
            #     inc_ind, 
            #     dir0,
            #     sigma_dir0, 
            #     norm0, 
            #     sigma_norm0,
            #     n_lut, 
            #     d_lut, 
            #     i_lut, 
            #     c_lut,
            #     self.fwdm.w_u, 
            #     self.fwdm.w_v,
            #     dual_pol)
            # w_u, w_v, wave_dop, j1a, j1b, j1d0, u0_res, v0_res, nrcs_res, imacs_res = _res
            
            # sigma_nrcs_scl = (10**(sigma_nrcs_db/10) - 1)
            sigma_nrcs_scl = 0.2
            _res = self.__ret_l2_cart_loop_old(
                nrcs,
                imacs, 
                cut_off,
                sigma_nrcs_scl, 
                weight_nrcs,
                sigma_imacs, 
                weight_imacs,
                pol, 
                inc_ind, 
                dir0,
                sigma_dir0, 
                norm0, 
                sigma_norm0,
                n_lut, 
                d_lut, 
                i_lut, 
                c_lut,
                self.fwdm.w_u, 
                self.fwdm.w_v)
            
            w_u, w_v, wave_dop, j1a, j1b, j1d0 = _res

            # apply some filtering if you want
            wave_dop = wave_dop.reshape(shp_in)
            if wave_dop.ndim == 3:
                if window is not None:
                    for it in range(shp_in[-1]):
                        ws = int(np.floor(self.wave_doppler_corr_length/self.grid_spacing))
                        wave_dop[:, :, it] = drtls.smooth(wave_dop[:, :, it], ws, window=window)
            
            # return (w_u.reshape(shp_in[:-2]), w_v.reshape(shp_in[:-2]), wave_dop, j1a, j1b, j1d0, u0_res, v0_res, nrcs_res, imacs_res)
            return (w_u.reshape(shp_in[:-1]), w_v.reshape(shp_in[:-1]), wave_dop, j1a, j1b, j1d0)

        else:
            print("Not implemented!")
            return 0


    @staticmethod
    # @njit
    def __ret_l2_cart_loop(nrcs: np.ndarray,
                           dop: np.ndarray, 
                           imacs: np.ndarray,
                           cut_off: np.ndarray, 
                           sigma_nrcs: np.ndarray,
                           weight_nrcs: np.ndarray,
                           sigma_imacs: float, 
                           weight_imacs: np.ndarray,
                           pol: str, 
                           inc_ind: np.ndarray,
                           dir0: np.ndarray, 
                           sigma_dir0: float, 
                           norm0: np.ndarray,
                           sigma_norm0: float, 
                           nrcs_lut: xr.DataArray,
                           dca_lut: xr.DataArray, 
                           imacs_lut: xr.DataArray,
                           cut_off_lut: xr.DataArray, 
                           w_u_v: np.ndarray,
                           w_v_v: np.ndarray,
                           dual_pol: bool,
                           progress_bar: Optional[bool] = True,
                           ):
        
        # Numba does not like xarrays so we have to do this
        # xarrays/np.arrays should all be correctly sorted before being passed to this function!
        if pol == 'M':
            pol_ind = 1
        else:
            pol_ind = 0
        
        # Flatten inputs, per sat, per polarization
        nrcs_f      = nrcs.reshape((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1])),nrcs.shape[-2],nrcs.shape[-1]))
        nrcs_std_f  = sigma_nrcs.reshape((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1])),nrcs.shape[-2],nrcs.shape[-1]))
        cut_off_f   = cut_off.reshape((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1])),nrcs.shape[-2],nrcs.shape[-1]))
        imacs_f     = imacs.reshape((int(imacs.size/(imacs.shape[-2]*imacs.shape[-1])),imacs.shape[-2],imacs.shape[-1]))
        
        if norm0 is not None and dir0 is not None:
            norm0_f     = norm0.reshape((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1]))))
            dir0_f      = dir0.reshape((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1]))))
        else:
            norm0_f     = np.nan*np.ones((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1]))))
            dir0_f      = np.nan*np.ones((int(nrcs.size/(nrcs.shape[-2]*nrcs.shape[-1]))))
        

        ww_u = np.zeros((nrcs_f.shape[0]), dtype=np.float64)
        ww_v = np.zeros((nrcs_f.shape[0]), dtype=np.float64)
        wdir = np.arctan2(w_v_v.reshape((w_v_v.size, 1)), w_u_v.reshape((1, w_u_v.size,)))

        # Initialize outputs
        j1amat          = np.full((nrcs_f.shape[0]), np.nan)
        j1bmat          = np.full((nrcs_f.shape[0]), np.nan)
        j1d0mat         = np.full((nrcs_f.shape[0]), np.nan)
        u0_res_mat      = np.full((nrcs_f.shape[0]), np.nan)
        v0_res_mat      = np.full((nrcs_f.shape[0]), np.nan)
        if dual_pol:
            nrcs_res_mat    = np.full((nrcs_f.shape[0], 3, 2), np.nan)
        else:
            nrcs_res_mat    = np.full((nrcs_f.shape[0], 3), np.nan)
        imacs_res_mat   = np.full((nrcs_f.shape[0], 3), np.nan)
        wave_dop        = np.zeros(nrcs_f.shape)
        nus             = nrcs_lut.shape[0]
        
        # Loop over all pixels
        pg = progress_bar
        for ind in tools.progress(0, nrcs_f.shape[0], step=1, progress_bar=pg):

            # Do not try to invert NaNs (ie. at the burst edges)
            if np.any(np.isnan(nrcs_f[ind])):
                
                ww_u[ind]       = np.nan
                ww_v[ind]       = np.nan
                wave_dop[ind]   = np.nan
                j1amat[ind]     = np.nan
                j1bmat[ind]     = np.nan
                j1d0mat[ind]    = np.nan

            else:
                # This happens when the initial low-res result is a nan, but the current pixel is not,
                # i.e. at the burst edges
                if np.isnan(norm0_f[ind]) or np.isnan(dir0_f[ind]):
                    if ind > 0:
                        norm0_f[ind]    = norm0_f[ind-1]
                        dir0_f[ind]     = dir0_f[ind-1]
                    else:
                        norm0_f[ind]    = 0.
                        dir0_f[ind]     = 0.

                # cost function for first-guess estimate
                if norm0 is not None and dir0 is not None:
                    u0      = norm0_f[ind] * np.cos(dir0_f[ind])
                    v0      = norm0_f[ind] * np.sin(dir0_f[ind])
                    w_u_vf  = w_u_v.reshape((1, w_u_v.size))
                    w_v_vf  = w_v_v.reshape((w_v_v.size, 1))
                    u0_res  = w_u_vf - u0
                    v0_res  = w_v_vf - v0
                    # j1d0    = np.sqrt((u0_res)**2 + (v0_res)**2) / sigma_norm0**2
                    j1d0    = (u0_res**2 + v0_res**2) / sigma_norm0**2
                else:
                    j1d0    = np.zeros([w_u_v.size,w_v_v.size])

                # in the first guess we assume iwa=0.84 (fully developed) as nrcs has a weak dependence on wave age
                # we take therefore a cut-off index of 0 (cut-off at fully developed sea)
                cut_off_ind = 0

                # LUTs have the following indices:
                #   0: w_v 
                #   1: w_u 
                #   2: incidence 
                #   3: iwa
                #   4: sat
                #   5: pol

                # two-step retrieval
                it_max = 2
                v_temp = 10
                for it in range (0,it_max):
                    cut_off_tv = cut_off_f[ind]

                    # cost function for the NRCS
                    if dual_pol:
                        nrcs_tv     = nrcs_f[ind]
                        nrcs_var    = nrcs_std_f[ind]**2 + (10**(np.array([0.6, 0.2])/10) - 1)**2
                        nrcs_res    = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind).values - nrcs_tv)
                        j1a         = np.sum((nrcs_res * weight_nrcs[:,np.newaxis])**2 / nrcs_var, axis=(-2,-1))
                    else:
                        nrcs_tv     = nrcs_f[ind,:,pol_ind]
                        nrcs_var    = (nrcs_tv * (10**(0.1/10) - 1))**2
                        # nrcs_var    = nrcs_std_f[ind,:,pol_ind]**2 + (10**(0.6/10) - 1)**2
                        nrcs_res    = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values - nrcs_tv)
                        j1a         = np.sum(nrcs_res**2 * weight_nrcs**2 / nrcs_var, axis=-1)

                    # cost function for the iMACS
                    # in the first round we set the iMACS cost function to nearly zero, because iMACS needs a 'good' IWA
                    # if dual_pol:
                    imacs_tv    = imacs_f[ind,:,pol_ind]
                    imacs_var   = sigma_imacs ** 2
                    imacs_res   = (imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values - imacs_tv)
                    j1b         = np.sum((imacs_res * weight_imacs) ** 2 / imacs_var, axis=-1)
                    
                    
                    if it == 0:
                        j1b = np.zeros(j1a.shape)
                    else:
                    # FIXME: these settings are a bit arbitrary
                        if np.logical_and(np.mean(cut_off_tv) < 70,np.mean(cut_off_tv) > 0):
                            j1b = np.zeros(j1a.shape)
                    
                    # total cost function (NRCS + iMACS + first guess)
                    j1 = j1a + j1b + j1d0

                    # Get best overall fit
                    try:
                        v_ind, u_ind = np.unravel_index(np.nanargmin(j1), j1.shape)
                        
                    except(ValueError):
                        v_ind = -9999
                        u_ind = -9999    
                        
                    # find an updated estimate of the iwa from the cut-off and iterate one more time
                    if it == 0:
                        j2 = np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind]).values - cut_off_tv) ** 2, axis=(-2,-1))
                        
                        if np.mean(cut_off_tv) < 70:
                            j2 = np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind]).values - np.ones((3,2))*70) ** 2, axis=(-2,-1))
                            
                        cut_off_ind = np.argmin(j2)

                        # for whenever you do not want to use the cutoff (in par file set no_iwa=1)
                        if np.mean(cut_off_tv) == 0:
                            cut_off_ind = 0

                # get stress-equivalent wind speed
                if v_ind == -9999:
                    ww_u[ind]           = np.nan
                    ww_v[ind]           = np.nan
                    wave_dop[ind]       = np.nan
                    j1amat[ind]         = np.nan
                    j1bmat[ind]         = np.nan
                    j1d0mat[ind]        = np.nan
                    u0_res_mat[ind]     = np.nan 
                    v0_res_mat[ind]     = np.nan 
                    nrcs_res_mat[ind]   = np.nan
                    imacs_res_mat[ind]  = np.nan
                    
                else:
                    ww_u[ind] = w_u_v[u_ind]
                    ww_v[ind] = w_v_v[v_ind]

                    # get wave-Doppler
                    wave_dop[ind,:,:] = dca_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], iwa=cut_off_ind).values

                    # Update cost function values
                    j1amat[ind]             = j1a[v_ind, u_ind]
                    j1bmat[ind]             = j1b[v_ind, u_ind]
                    j1d0mat[ind]            = j1d0[v_ind, u_ind]
                    u0_res_mat[ind]         = u0_res[0, u_ind]
                    v0_res_mat[ind]         = v0_res[v_ind, 0]
                    nrcs_res_mat[ind]       = nrcs_res[v_ind, u_ind,:]
                    imacs_res_mat[ind]      = imacs_res[v_ind, u_ind]
                    

        j1amat          = np.reshape(j1amat,nrcs.shape[0:2])
        j1bmat          = np.reshape(j1bmat,nrcs.shape[0:2])
        j1d0mat         = np.reshape(j1d0mat,nrcs.shape[0:2])
        u0_res_mat      = np.reshape(u0_res_mat,nrcs.shape[0:2])
        v0_res_mat      = np.reshape(v0_res_mat,nrcs.shape[0:2])
        if dual_pol:
            nrcs_res_mat    = np.reshape(nrcs_res_mat,nrcs.shape)
        else:
            nrcs_res_mat    = np.reshape(nrcs_res_mat,nrcs.shape[0:3])
        imacs_res_mat   = np.reshape(imacs_res_mat,imacs.shape[0:3])

        return ww_u, ww_v, wave_dop, j1amat, j1bmat, j1d0mat, u0_res_mat, v0_res_mat, nrcs_res_mat, imacs_res_mat

    @staticmethod
    def __ret_l2_cart_loop_old(nrcs: np.ndarray, 
                           imacs: np.ndarray,
                           cut_off: np.ndarray, 
                           sigma_nrcs_scl: float,
                           weight_nrcs: np.ndarray,
                           sigma_imacs: float, 
                           weight_imacs: np.ndarray,
                           pol: str, 
                           inc_ind: np.ndarray,
                           dir0: np.ndarray, 
                           sigma_dir0: float, 
                           norm0: np.ndarray,
                           sigma_norm0: float, 
                           nrcs_lut: xr.DataArray,
                           dca_lut: xr.DataArray, 
                           imacs_lut: xr.DataArray,
                           cut_off_lut: xr.DataArray, 
                           w_u_v: np.ndarray,
                           w_v_v: np.ndarray,
                           progress_bar: Optional[bool] = True,
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray,
                                      np.ndarray, np.ndarray, np.ndarray]:
        
        # Numba does not like xarrays so we have to do this
        # xarrays/np.arrays should all be correctly sorted before being passed to this function!
        if pol == 'M':
            pol_ind = 1
        else:
            pol_ind = 0
        
        # Flatten inputs
        nrcs_f      = nrcs.reshape((int(nrcs.size/nrcs.shape[-1]),nrcs.shape[-1]))
        cut_off_f   = cut_off.reshape((int(nrcs.size/nrcs.shape[-1]),nrcs.shape[-1]))
        imacs_f     = imacs.reshape((int(imacs.size/imacs.shape[-1]),imacs.shape[-1]))
        norm0_f     = norm0.reshape((int(nrcs.size/nrcs.shape[-1])))
        dir0_f      = dir0.reshape((int(nrcs.size/nrcs.shape[-1])))
        
        # TODO remove w_u_v
        """Estimate wind using brute force loop."""
        ww_u = np.zeros((nrcs_f.shape[0]), dtype=np.float64)
        ww_v = np.zeros((nrcs_f.shape[0]), dtype=np.float64)
        wdir = np.arctan2(w_v_v.reshape((w_v_v.size, 1)),
                          w_u_v.reshape((1, w_u_v.size,)))

        
        j1amat  = np.full((nrcs_f.shape[0]), np.nan)
        j1bmat  = np.full((nrcs_f.shape[0]), np.nan)
        j1d0mat = np.full((nrcs_f.shape[0]), np.nan)

        fdca    = np.zeros(nrcs_f.shape)
        nus     = nrcs_lut.shape[0]
        
        # Loop over all pixels
        pg = progress_bar
        for ind in tools.progress(0, nrcs_f.shape[0], step=1, progress_bar=pg):
        # for ind in range(nrcs_f.shape[0]):

            # Do not try to invert NaNs (ie. at the burst edges)
            if any(np.isnan(nrcs_f[ind])):
                
                ww_u[ind]       = np.nan
                ww_v[ind]       = np.nan
                fdca[ind]       = np.nan
                j1amat[ind]     = np.nan
                j1bmat[ind]     = np.nan
                j1d0mat[ind]    = np.nan

            else:

                # This happens when the initial low-res result is a nan, but the current pixel is not,
                # i.e. at the burst edges
                if np.isnan(norm0_f[ind]) or np.isnan(dir0_f[ind]):
                    if ind > 0:
                        norm0_f[ind] = norm0_f[ind-1]
                        dir0_f[ind] = dir0_f[ind-1]
                    else:
                        norm0_f[ind] = 0.
                        dir0_f[ind] = 0.


                # cost function for first-guess estimate
                u0 = norm0_f[ind] * np.cos(dir0_f[ind])
                v0 = norm0_f[ind] * np.sin(dir0_f[ind])
                w_u_vf = w_u_v.reshape((1, w_u_v.size))
                w_v_vf = w_v_v.reshape((w_v_v.size, 1))
                j1d0 = (np.sqrt((w_u_vf - u0)**2 + (w_v_vf - v0)**2) / sigma_norm0**2)

                # in the first guess we assume iwa=0.84 (fully developed) as nrcs has a weak dependence on wave age
                # we take therefore a cut-off index of 0 (cut-off at fully developed sea)
                cut_off_ind = 0

                # LUTs have the following indices:
                #   0: w_u 
                #   1: w_v 
                #   2: incidence 
                #   3: iwa
                #   4: pol
                #   5: sat

                # two-step retrieval
                it_max = 2
                v_temp = 10
                
                j1a = 1000 * np.ones_like(j1d0)
                j1b = 1000 * np.ones_like(j1d0)
                
                for it in range (0,it_max):
                    cut_off_tv = cut_off_f[ind]

                    # cost function for the NRCS
                    nrcs_tv = nrcs_f[ind]
                    var_nrcs = (sigma_nrcs_scl * nrcs_tv) ** 2
                    _diff = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values - nrcs_tv)**2
                    # _diff = (nrcs_lut[:, :, inc_ind[ind], cut_off_ind, pol_ind, :].values - nrcs_tv)**2
                    j1a = np.sum(_diff * weight_nrcs**2 / var_nrcs, axis=-1)

                    # cost function for the iMACS
                    # in the first round we set the iMACS cost function to nearly zero, because iMACS needs a 'good' IWA
                    imacs_tv = imacs_f[ind]
                    var_imacs = sigma_imacs ** 2
                    _diff = (imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values - imacs_tv) ** 2
                    j1b = np.sum(_diff * weight_imacs ** 2 / var_imacs, axis=-1)
                    if it == 0:
                        j1b = np.zeros(j1a.shape)
                    else:
                        # FIXME: these settings are a bit arbitrary
                        if np.logical_and(np.mean(cut_off_tv) < 70,np.mean(cut_off_tv) > 0):
                            j1b = np.zeros(j1a.shape)

                    # total cost function (NRCS + iMACS + first guess)
                    j1 = j1a + j1b + j1d0

                    # Get best overall fit
                    v_ind, u_ind = np.unravel_index(np.nanargmin(j1), j1.shape)

                    # find an updated estimate of the iwa from the cut-off and iterate one more time
                    if it == 0:
                        j2 = np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], pol=pol_ind).values - cut_off_tv) ** 2, axis=-1)
                        # j2 = np.sum((cut_off_lut[v_ind, u_ind, inc_ind[ind], :, pol_ind, :] - cut_off_tv) ** 2, axis=-1)
                        if np.mean(cut_off_tv) < 70:
                            j2=np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], pol=pol_ind).values - np.ones(3)*70) ** 2, axis=-1)
                        cut_off_ind = np.argmin(j2)

                        # for whenever you do not want to use the cutoff (in par file set no_iwa=1)
                        if np.mean(cut_off_tv) == 0:
                            cut_off_ind = 0

                # get stress-equivalent wind speed
                ww_u[ind] = w_u_v[u_ind]
                ww_v[ind] = w_v_v[v_ind]

                # get wave-Doppler
                fdca[ind] = dca_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values
                # fdca[ind] = dca_lut[v_ind, u_ind, inc_ind[ind], cut_off_ind, pol_ind, :]

                # Update cost function values
                j1amat[ind]  = j1a[v_ind, u_ind]
                j1bmat[ind]  = j1b[v_ind, u_ind]
                j1d0mat[ind] = j1d0[v_ind, u_ind]

        j1amat  = np.reshape(j1amat,nrcs.shape[0:2])
        j1bmat  = np.reshape(j1bmat,nrcs.shape[0:2])
        j1d0mat = np.reshape(j1d0mat,nrcs.shape[0:2])

        return ww_u, ww_v, fdca, j1amat, j1bmat, j1d0mat


    def tscv(self, 
             dop_radar: np.ndarray, 
             wave_dop: np.ndarray,
             s1_weight: Optional[float] = 1,
             weighted: Optional[bool] = True,
             sigma_dca: Optional[float] = None,
             cov_geo: Optional[np.ndarray] = None
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """

        :param dca_radar: estimated geophysical Doppler
        :param dca_fwd: estimated wave-Doppler
        :return: a tuple with the estimated tscv, and the forward and inverse
                 matrices relating LoS Doppler with TSC
        """
        if weighted and not (sigma_dca is None):
            s1_weight = 1  # Weight is derived from sigma_dca
        else:
            weighted = False
        wl = cnst.c / self.f0
        inc_m_r_ = (self.obs_geo_a.inc_m)
        inc_b_a_r_ = (self.obs_geo_a.inc_b)
        inc_b_b_r_ = (self.obs_geo_b.inc_b)
        bist_ang_a_r_ = (self.obs_geo_a.bist_ang)
        bist_ang_b_r_ = (self.obs_geo_b.bist_ang)
        if type(inc_m_r_) is np.ndarray:
            inc_m_r = inc_m_r_
            inc_b_a_r = inc_b_a_r_
            bist_ang_a_r = bist_ang_a_r_
            inc_b_b_r = inc_b_b_r_
            bist_ang_b_r = bist_ang_b_r_
        else:
            inc_m_r = np.array(inc_m_r_)
            inc_b_a_r = np.array(inc_b_a_r_)
            bist_ang_a_r = np.array(bist_ang_a_r_)
            inc_b_b_r = np.array(inc_b_b_r_)
            bist_ang_b_r = np.array(bist_ang_b_r_)
            if dop_radar.ndim == 2:
                inc_m_r = inc_m_r.reshape((1, 1))
                inc_b_a_r = inc_b_a_r.reshape((1, 1))
                bist_ang_a_r = bist_ang_a_r.reshape((1, 1))
                inc_b_b_r = inc_b_b_r.reshape((1, 1))
                bist_ang_b_r = bist_ang_b_r.reshape((1, 1))
        if self.stereo:
            a = np.zeros(inc_m_r.shape + (3, 2))
            a[..., 2, 0] = - 1 / wl * (np.sin(inc_m_r) + np.sin(inc_b_b_r) * np.cos(bist_ang_b_r))
            a[..., 2, 1] = 1 / wl * np.sin(inc_b_b_r) * np.sin(bist_ang_b_r)
        else:
            a = np.zeros(inc_m_r.shape + (2, 2))

        # The product with  np.sqrt(s1_weight) is a hack,
        # we make the signal smaller
        # so that it weights less in the inversion
        a[..., 0, 0] = - 1 / wl * 2 * np.sin(inc_m_r) * np.sqrt(s1_weight)
        a[..., 0, 1] = 0
        a[..., 1, 0] = - 1 / wl * (np.sin(inc_m_r) + np.sin(inc_b_a_r) * np.cos(bist_ang_a_r))
        a[..., 1, 1] = 1 / wl * np.sin(inc_b_a_r) * np.sin(bist_ang_a_r)
        if weighted:
            if self.stereo:
                cov = np.zeros(dop_radar.shape + (3,))
            else:
                cov = np.zeros(dop_radar.shape + (2,))
            for i_s in range(cov.shape[-1]):
                # Here we
                cov[..., i_s, i_s] = (sigma_dca[..., i_s])**2
            if not (cov_geo is None):
                cov = cov + cov_geo
            W = np.linalg.inv(cov)
            # TODO out of the function ?

            def pseudo_weighted_inverse(A, W):

                AtW = np.einsum('...ji,...jk->...ik', A, W)
                AtWA = np.einsum('...ij,...jk->...ik', AtW, A)
                AtWA_inv = np.linalg.inv(AtWA)
                Awpseudoi = np.einsum('...ij,...jk->...ik', AtWA_inv, AtW)
                return Awpseudoi

            b = pseudo_weighted_inverse(a, W)
        else:
            # Pseudo inverse of a
            b = np.linalg.pinv(a)

        # d_dop = dop_radar - wave_dop[:,:,:,1]
        d_dop = dop_radar - wave_dop
        # To complete the hack... we also make the observation
        # smaller. s1_weight is set to 1 if we are doing a proper
        # weighting...
        d_dop[..., 0] = d_dop[..., 0] * np.sqrt(s1_weight)
        if d_dop.ndim > 1:
            tscv = np.einsum("...ij,...j->...i", b, d_dop)
        else:
            tscv = np.einsum("ij,j->i", b, d_dop)
        
        return tscv, a, b

    def tscv2doppler(self):
        wl = cnst.c / self.f0
        inc_m_r = (self.obs_geo_a.inc_m)
        inc_b_r_a = (self.obs_geo_a.inc_b)
        bist_ang_r_a = (self.obs_geo_a.bist_ang)
        if self.stereo:
            inc_b_r_b = (self.obs_geo_b.inc_b)
            bist_ang_r_b = (self.obs_geo_b.bist_ang)
            a = np.zeros((3, 2))
            _col1 = np.sin(inc_m_r) + np.sin(inc_b_r_b) * np.cos(bist_ang_r_b)
            _col2 = np.sin(inc_b_r_b) * np.sin(bist_ang_r_b)
            a[2, :] = 1 / wl * np.array([_col1, _col2])
        else:
            a = np.zeros((2, 2))
        a[0, :] = 1 / wl * np.array([2 * np.sin(inc_m_r), 0])
        _col1 = np.sin(inc_m_r) + np.sin(inc_b_r_a) * np.cos(bist_ang_r_a)
        a[1, :] = 1 / wl * np.array([_col1,
                                     np.sin(inc_b_r_a) * np.sin(bist_ang_r_a)])
        return a


# %% End of class
if __name__ == '__main__':
    # %% Prepare....
    from stereoid.oceans import FwdModel
    from stereoid.instrument import ObsGeo
    from stereoid.oceans.scene_preparation import SceneGenerator
    datadir = "/Users/plopezdekker/Documents/WORK/STEREOID/DATA/ScatteringModels/Oceans"
    fname = "C_band_nrcs_dop_ocean_simulation.nc"
    fnameisv = "C_band_isv_ocean_simulation.nc"
    obsgeo = ObsGeo(35, 36, 40)
    # %% Forward model, this takes some time
    fwdm = FwdModel(datadir, os.path.join(datadir, fnameisv),
                    dspd=2, duvec=0.25)
    # fwdm = FwdModelMonostaticProxy(os.path.join(datadir, fname),
    #                               os.path.join(datadir, fnameisv), dspd=0.25)
    # %% Retrieval model
    ret = RetrievalModel(fwdm, obsgeo, cartesian=True)
    # %% Scene
    U = 8
    Udir = 0
    sgm = SceneGenerator(fwdm, (10, 10), wspd=U, wdir=Udir, cartesian=True)
    fwdm.inc_min
    fwdm.inc_step
    # %% Run scene generator
    sgm.wdir = 0
    fwdm.sigma_nrcs_db = 0.1
    snrcs, sdca = sgm.l1(obsgeo)
    snrcs[0, 2]
    # snrcs[0]
    # %% run retrieval
    w_u, w_v, dca_fwd = ret.retrieval_1(snrcs, 0, dir0=10)
    obsgeo.inc_m
    ret.incm_ind
    fwdm.incv[30]
    w_u[9, 3], w_v[9, 3]
    w_u.mean(), w_v.mean()
