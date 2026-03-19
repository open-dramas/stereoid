import numpy as np
import xarray as xr

from drama import constants as cnst # type: ignore
from drama.geo.bistatic_pol import CompanionPolarizations # type: ignore

import stereoid.utils.tools as tools
from stereoid.oceans.forward_models.forward_model import ind_clip
from scipy.ndimage import gaussian_filter

# %% RetrievalModel class

class RetrievalModel(object):
    def __init__(
        self, 
        fwd_model, 
        obs_geo_a, 
        obs_geo_b,
        grid_spacing = 1e3,
        wave_doppler_corr_length = 20e3,
        cartesian = True,
        progress_bar = True,
        f0=5.405e9
    ):
        
        self.progress_bar   = progress_bar
        self.f0             = f0
        self.fwdm           = fwd_model
        self.obs_geo_a      = obs_geo_a
        self.obs_geo_b      = obs_geo_b
        self.cartesian      = cartesian
        
        # Set inc to smallest in LUT
        self.incm           = 0
        self.incb           = 0
        
        self.stereo         = self.fwdm.stereo
        
        # read from obs_geo
        self.__inc_m        = self.obs_geo_a.inc_m
        
        if self.obs_geo_a.degrees:
            self.__inc_m_d  = self.__inc_m
        else:
            self.__inc_m_d  = np.degrees(self.__inc_m)
            
        self.incm_ind       = ind_clip(np.round((self.__inc_m_d - self.fwdm.inc_min)/ self.fwdm.inc_step).astype(int), self.fwdm.incv.size)
        self.__inc_b        = self.obs_geo_a.inc_b
        
        # The following is to work with a monostatic equivalent, which should be phased out
        self.__incb_eq      = (self.__inc_b + self.__inc_m) / 2
        self.incb_ind       = ind_clip(np.round((self.__incb_eq - self.fwdm.inc_min)/ self.fwdm.inc_step).astype(int), self.fwdm.incv.size)
        self.__bist_ang_az  = self.obs_geo_a.bist_ang

        if type(self.__bist_ang_az) == np.ndarray:
            self.bist_wdir_indoff = (np.round(self.__bist_ang_az / 2 / self.fwdm.wdir_step)).astype(int)
        else:
            self.bist_wdir_indoff = int(np.round(self.__bist_ang_az / 2 / self.fwdm.wdir_step))
        
        self.luts_ready                 = False
        self.grid_spacing               = grid_spacing
        self.wave_doppler_corr_length   = wave_doppler_corr_length

    def check_obs_geo(self):
        uptodate = (np.all(self.obs_geo_a.inc_m == self.__inc_m) and
                    np.all(self.obs_geo_a.inc_b == self.__inc_b) and
                    np.all(self.obs_geo_a.bist_ang == self.__bist_ang_az))
        if uptodate:
            return True
        
        else:
            self.__inc_m            = self.obs_geo_a.inc_m
            self.incm_ind           = ind_clip(np.round((self.__inc_m-self.fwdm.inc_min)/self.fwdm.inc_step).astype(int),self.fwdm.incv.size)
            self.__inc_b            = self.obs_geo_a.inc_b
            self.__incb_eq          = (self.__inc_b + self.__inc_m) / 2
            self.incb_ind           = np.abs(self.fwdm.incv - self.__incb_eq).argmin()
            self.__bist_ang_az      = self.obs_geo_a.bist_ang
            self.bist_wdir_indoff   = int(np.round(self.__bist_ang_az / 2 / self.fwdm.wdir_step))
            self.luts_ready         = False
            return False


    def prepare_luts(self):
        
        # LUTs have the following indices:
        #   0: w_v 
        #   1: w_u 
        #   2: incidence 
        #   3: iwa
        #   4: sat
        #   5: pol
        order = ['w_v','w_u','incidence','iwa','sat','pol']

        self.nrcs_lut       = self.fwdm.nrcs_crt.transpose(*order)
        self.dca_lut        = self.fwdm.dca_crt.transpose(*order)
        self.imacs_lut      = self.fwdm.imacs_crt.transpose(*order)
        self.cut_off_lut    = self.fwdm.cut_off_crt.transpose(*order)

        # Make sure everything is sorted in the correct order
        self.nrcs_lut       = tools.sort_dataset(self.nrcs_lut)
        self.dca_lut        = tools.sort_dataset(self.dca_lut)
        self.imacs_lut      = tools.sort_dataset(self.imacs_lut)
        self.cut_off_lut    = tools.sort_dataset(self.cut_off_lut)

        self.luts_ready = True

    def retrieval_2(
        self, 
        nrcs: np.ndarray, 
        imacs: np.ndarray, 
        cut_off: np.ndarray,
        dop,
        inc,
        dir0,
        norm0,
        tscv,
        pyramid_ind,
        pol,
        lat,
        par
    ):
          
        """
        Estimate wind using brute force loop.
        Parameters
        ----------
        nrcs: np.ndarray, 
        imacs: np.ndarray, 
        cut_off: np.ndarray,
        dir0: np.ndarray,
        norm0: np.ndarray,
        pyramid_ind,  
        par,

        Returns
        -------

        """
        
        # Read params
        ind             = pyramid_ind
        if ind > 1:
            ind = 1
            
        sigma_nrcs_db   = getattr(par,'sigma_nrcs_db')
        sigma_imacs     = np.atleast_1d(np.asarray(getattr(par,'sigma_imacs')))[ind]
        sigma_norm0     = np.atleast_1d(np.asarray(getattr(par,'sigma_norm0')))[ind]
        sigma_nrcs_scl  = (10**(sigma_nrcs_db/10) - 1)
        weight_imacs    = getattr(par,'weight_imacs')[ind]
        weight_nrcs     = getattr(par,'weight_nrcs')[ind]
        shp_in          = nrcs.shape
        
        # Read LUT data
        if not (self.check_obs_geo() and self.luts_ready):
            self.prepare_luts()

        # Take care of NaNs
        nrcs_lut    = xr.where(np.isnan(self.nrcs_lut), 1e3, self.nrcs_lut)
        dca_lut     = xr.where(np.isnan(self.dca_lut), 1e3, self.dca_lut)
        imacs_lut   = xr.where(np.isnan(self.imacs_lut), 1e3, self.imacs_lut)
        cut_off_lut = xr.where(np.isnan(self.cut_off_lut), 1e3, self.cut_off_lut)
        inc_ind     = self.incm_ind_lr + np.zeros(nrcs.shape[:2]).astype(int) # type: ignore
        inc_ind     = inc_ind.flatten()
        
        # Numba does not like xarrays so we have to do this
        # xarrays/np.arrays should all be correctly sorted before being passed to this function!
        if pol == 'M':
            pol_ind = 1
        elif pol == 'm':
            pol_ind = 0
        else:
            pol_ind = None
        
        if pol == 'dual' and pyramid_ind == 2:    
            # Pol decomposition
            pol_ratio       = nrcs[:,:,:,0]/nrcs[:,:,:,1]
            
            mission_cfg     = getattr(par,'mission_config_file')
            dau             = getattr(par,'dau')
            polgeo_a        = CompanionPolarizations(mission_cfg, dau/7.4e3)
            polgeo_b        = CompanionPolarizations(mission_cfg, -dau/7.4e3)
            
            # Rotation angles
            ascending       = getattr(par,'ascending')
            phi_p_a         = polgeo_a.inc2PTProt(inc, ascending=ascending)
            phi_p_b         = polgeo_b.inc2PTProt(inc, ascending=ascending)
            
            # First estimate of mm and MM NRCSs
            nrcs_mm_a       = nrcs[:,:,1,0] / (np.sin(phi_p_a[:])**2)
            nrcs_MM_a       = nrcs[:,:,1,1] / (np.cos(phi_p_a[:])**2)
            nrcs_mm_b       = nrcs[:,:,2,0] / (np.sin(phi_p_b[:])**2)
            nrcs_MM_b       = nrcs[:,:,2,1] / (np.cos(phi_p_b[:])**2)

            # Decomposition into scalar and regular components
            A_a             = np.zeros(inc.shape+(2,2))+1
            A_a[...,1,0]    = (polgeo_a.inc2Elfouhailiynorm(inc, txpol='m', ascending=ascending)**2) / (polgeo_a.inc2Elfouhailiynorm(inc, txpol='M', ascending=ascending)**2)
            
            A_b             = np.zeros(inc.shape+(2,2))+1
            A_b[...,1,0]    = (polgeo_b.inc2Elfouhailiynorm(inc, txpol='m', ascending=ascending)**2) / (polgeo_b.inc2Elfouhailiynorm(inc, txpol='M', ascending=ascending)**2)
            
            iA_a            = np.linalg.inv(A_a)
            aux             = np.einsum("...ij,...j->...i", iA_a, np.stack([nrcs_MM_a, nrcs_mm_a], axis=-1))
            nrcs_eMM_r_a    = aux[...,0]
            nrcs_e_s_a      = aux[...,1]
            
            iA_b            = np.linalg.inv(A_b)
            aux             = np.einsum("...ij,...j->...i", iA_b, np.stack([nrcs_MM_b, nrcs_mm_b], axis=-1))
            nrcs_eMM_r_b    = aux[...,0]
            nrcs_e_s_b      = aux[...,1]
            
            # NRCS cant be negative. Any negative Bragg component is an overestimation of the scalar component
            correction                      = -1*nrcs_eMM_r_a[nrcs_eMM_r_a < 0] + 1e-4
            nrcs_e_s_a[nrcs_eMM_r_a < 0]    = nrcs_e_s_a[nrcs_eMM_r_a < 0] - correction
            nrcs_eMM_r_a[nrcs_eMM_r_a < 0]  = nrcs_eMM_r_a[nrcs_eMM_r_a < 0] + correction
            
            correction                      = -1*nrcs_eMM_r_b[nrcs_eMM_r_b < 0] + 1e-4
            nrcs_e_s_b[nrcs_eMM_r_b < 0]    = nrcs_e_s_b[nrcs_eMM_r_b < 0] - correction
            nrcs_eMM_r_b[nrcs_eMM_r_b < 0]  = nrcs_eMM_r_b[nrcs_eMM_r_b < 0] + correction
            
            # Convert components back to VM pol
            # nrcs_VM_r_a     = np.cos(phi_p_a)**2 * nrcs_eMM_r_a
            # nrcs_VM_r_b     = np.cos(phi_p_b)**2 * nrcs_eMM_r_b
            nrcs_VM_s_a     = np.cos(phi_p_a)**2 * nrcs_e_s_a
            nrcs_VM_s_b     = np.cos(phi_p_b)**2 * nrcs_e_s_b
            
            # # FIXME: This is a quick estimate of the proportion of wave breaking caused by wave-current vs 
            # # wave-wave interaction. Wave-wave is in the GMF, wave-current is not. This needs to be estimated somehow.
            # # Alternatively, a Bragg-only GMF needs to be generated.
            # tscv_no_wnd, _, _       = self.tscv(dop[:,:,:,1], np.zeros_like(dop[:,:,:,1]), s1_weight=0.25)
            # tsc_u                   = nan_gaussian_filter2(tscv_no_wnd[:,:,0], 5, axes=(0,1))
            # tsc_v                   = nan_gaussian_filter2(tscv_no_wnd[:,:,1], 5, axes=(0,1))
            # dx                      = 1e3
            # dy                      = 1e3
            # f_cor                   = 2*7.2921e-5*np.sin(lat*np.pi/180)
            # dvtscf_dy, dvtscf_dx    = np.gradient(tsc_v, dy, dx)
            # dutscf_dy, dutscf_dx    = np.gradient(tsc_u, dy, dx)
            # vort                    = (dvtscf_dx - dutscf_dy)/f_cor
            # div                     = (dutscf_dx + dvtscf_dy)/f_cor
            # vort[np.isnan(vort)]    = 0
            # factor                  = np.abs(vort)**2
            # factor[factor>1]        = 1
            
            tsc_u                       = nan_gaussian_filter2(tscv[:,:,0], 2, axes=(0,1))
            tsc_v                       = nan_gaussian_filter2(tscv[:,:,1], 2, axes=(0,1))
            factor                      = np.sqrt(tsc_u**2+tsc_v**2)/1.5 * 0.67
            factor[factor>1]            = 1
            factor[np.isnan(factor)]    = 0
            # dx                          = 1e3
            # dy                          = 1e3
            # dvtsc_dy, dvtsc_dx          = np.gradient(tsc_v, dy, dx)
            # dutsc_dy, dutsc_dx          = np.gradient(tsc_u, dy, dx)
            
            # Estimated wave direction from wind dir (maybe use doppler/imacs somehow)
            # tsc_fac = 1 + dutsc_dx*np.cos(dir0)**2 + dutsc_dy*dvtsc_dx*np.cos(dir0)**2*np.sin(dir0)**2 + dvtsc_dy*np.sin(dir0)**2
            
            # vort[np.isnan(vort)]        = 0
            # factor                      = np.abs(vort)**2
            # factor[factor>1]            = 1
            
            wb_tsc_ha                   = nrcs_VM_s_a * factor
            wb_tsc_hb                   = nrcs_VM_s_b * factor
            wb_tsc_s1                   = (wb_tsc_ha+wb_tsc_hb)/2 # Estimate S1 term. This is just an average, probably wrong
            wb_tsc                      = np.stack([wb_tsc_s1,wb_tsc_ha,wb_tsc_hb],axis=-1)
            
            # Threshold to remove artifacts from the vorticity estimate, i.e. caused by fronts
            threshold   = 0.006
            err_flag    = np.zeros_like(wb_tsc_ha)
            err_flag[np.any(wb_tsc>threshold,axis=-1)] = 1
            
            # Apply correction to observed nrcs
            nrcs_in         = nrcs.copy()
            nrcs[:,:,0,1]   = nrcs_in[:,:,0,1] - wb_tsc_s1 
            nrcs[:,:,1,1]   = nrcs_in[:,:,1,1] - wb_tsc_ha 
            nrcs[:,:,2,1]   = nrcs_in[:,:,2,1] - wb_tsc_hb
            
            pol_ind = 1
            nrcs    = nrcs[:,:,:,pol_ind]
            imacs   = imacs[:,:,:,pol_ind]
            cut_off = cut_off[:,:,:,pol_ind]
            shp_in  = shp_in[0:3]
         
        if pol == 'dual' and (pyramid_ind == 0 or pyramid_ind == 1):   
            pol_ind = 1
            nrcs    = nrcs[:,:,:,pol_ind]
            imacs   = imacs[:,:,:,pol_ind]
            cut_off = cut_off[:,:,:,pol_ind]
            shp_in  = shp_in[0:3]
        
        # Flatten inputs/outputs
        shp_l1b_flat    = (-1,) + nrcs.shape[2:]
        shp_l1c_flat    = (-1,) + imacs.shape[2:]
        
        nrcs_f          = nrcs.reshape(shp_l1b_flat)
        cut_off_f       = cut_off.reshape((-1,3))
        imacs_f         = imacs.reshape(shp_l1c_flat)
        norm0_f         = norm0.reshape(-1)
        dir0_f          = dir0.reshape(-1)
        
        # Initialize outputs        
        wnd_u           = np.zeros((nrcs_f.shape[0]))
        wnd_v           = np.zeros((nrcs_f.shape[0]))
        wave_dop        = np.zeros((nrcs_f.shape[0],3))
        j1amat          = np.full((nrcs_f.shape[0]), np.nan)
        j1bmat          = np.full((nrcs_f.shape[0]), np.nan)
        j1d0mat         = np.full((nrcs_f.shape[0]), np.nan)
        u0_err_mat      = np.zeros((nrcs_f.shape[0]))
        v0_err_mat      = np.zeros((nrcs_f.shape[0]))
        nrcs_err_mat    = np.zeros((nrcs_f.shape[0],3))
        macs_err_mat    = np.zeros((nrcs_f.shape[0],3))
        coff_err_mat    = np.zeros((nrcs_f.shape[0],3))

        # Loop over all pixels
        for ind in tools.progress(0, nrcs_f.shape[0], step=1, progress_bar=True):
        # for ind in range(nrcs_f.shape[0]):

            # Do not try to invert NaNs (ie. at the burst edges)
            if np.any(np.isnan(nrcs_f[ind])):
                
                wnd_u[ind]      = np.nan
                wnd_v[ind]      = np.nan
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
                u0          = norm0_f[ind] * np.cos(dir0_f[ind])
                v0          = norm0_f[ind] * np.sin(dir0_f[ind])
                wnd_u_grid  = self.fwdm.w_u.reshape((1, self.fwdm.w_u.size))
                wnd_v_grid  = self.fwdm.w_v.reshape((self.fwdm.w_v.size, 1))
                u0_err      = wnd_u_grid - u0
                v0_err      = wnd_v_grid - v0
                init_err    = np.sqrt(u0_err**2 + v0_err**2)
                j1d0        = init_err/sigma_norm0**2

                # in the first guess we assume iwa=0.84 (fully developed) as nrcs has a weak dependence on wave age
                # we take therefore a cut-off index of 0 (cut-off at fully developed sea)
                cut_off_ind = 0
                u_ind       = 0
                v_ind       = 0

                # LUTs have the following indices:
                #   0: w_v 
                #   1: w_u 
                #   2: incidence 
                #   3: iwa
                #   4: sat
                #   5: pol

                # two-step retrieval
                it_max = 2
                for it in range (0,it_max):
                    cut_off_tv = cut_off_f[ind]

                    # cost function for the NRCS
                    nrcs_tv     = nrcs_f[ind]
                    var_nrcs    = (sigma_nrcs_scl * nrcs_tv) ** 2
                    # if pol == 'dual':
                    #     # _diff       = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind).values - nrcs_tv)**2
                    #     # j1a         = np.sum(_diff * weight_nrcs[:,np.newaxis]**2 / var_nrcs, axis=(-2,-1))
                    #     _diff       = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind, sat=slice(1,3)).values - nrcs_tv)**2
                    #     j1a         = np.sum(_diff * weight_nrcs**2 / var_nrcs, axis=-1)
                    # else:
                    nrcs_err    = (nrcs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values - nrcs_tv)
                    j1a         = np.sum(nrcs_err**2 * weight_nrcs**2 / var_nrcs, axis=-1)
                    
                    # MACS ratio
                    # in the first round we set the iMACS cost function to nearly zero, because iMACS needs a 'good' IWA
                    imacs_tv    = np.imag(imacs_f[ind])/np.real(imacs_f[ind])
                    var_imacs   = sigma_imacs ** 2
                    # if pol == 'dual':
                    #     # lut_norm    = ( np.imag(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind).values) /
                    #     #                 np.real(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind).values) )
                    #     # _diff       = (lut_norm - imacs_tv) ** 2
                    #     # j1b         = np.sum(_diff * weight_imacs[:,np.newaxis] ** 2 / var_imacs, axis=(-2,-1))
                    #     lut_norm    = ( np.imag(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind, sat=slice(1,3)).values) /
                    #                     np.real(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind, sat=slice(1,3)).values) )
                    #     _diff       = (lut_norm - imacs_tv) ** 2
                    #     j1b         = np.sum(_diff * weight_imacs ** 2 / var_imacs, axis=-1)
                    # else:
                    lut_norm    = ( np.imag(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values) /
                                    np.real(imacs_lut.isel(incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values) )
                    macs_err    = (lut_norm - imacs_tv)
                    j1b         = np.sum(macs_err**2 * weight_imacs ** 2 / var_imacs, axis=-1)
                    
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
                        # if pol == 'dual':
                        #     # j2 = np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind]).values - cut_off_tv) ** 2, axis=(-2,-1))
                        #     j2 = np.sum((cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], pol=pol_ind).values - cut_off_tv) ** 2, axis=-1)
                        # else:
                        coff_err = cut_off_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], pol=pol_ind).values - cut_off_tv
                        j2 = np.sum(coff_err ** 2, axis=-1)
                        
                        cut_off_ind = np.argmin(j2)

                        # for whenever you do not want to use the cutoff (in par file set no_iwa=1)
                        if np.mean(cut_off_tv) == 0:
                            cut_off_ind = 0

                # get stress-equivalent wind speed
                wnd_u[ind] = self.fwdm.w_u[u_ind]
                wnd_v[ind] = self.fwdm.w_v[v_ind]

                # get wave-Doppler
                # if pol == 'dual':
                #     # wave_dop[ind]   = dca_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], iwa=cut_off_ind).values
                #     wave_dop[ind]   = dca_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values
                # else:
                wave_dop[ind]   = dca_lut.isel(w_v=v_ind, w_u=u_ind, incidence=inc_ind[ind], iwa=cut_off_ind, pol=pol_ind).values

                # Update cost function values
                j1amat[ind]         = j1a[v_ind, u_ind] # type: ignore
                j1bmat[ind]         = j1b[v_ind, u_ind] # type: ignore
                j1d0mat[ind]        = j1d0[v_ind, u_ind]
                u0_err_mat[ind]     = np.squeeze(u0_err)[u_ind]
                v0_err_mat[ind]     = np.squeeze(v0_err)[v_ind]
                nrcs_err_mat[ind]   = nrcs_err[v_ind, u_ind] # type: ignore
                macs_err_mat[ind]   = macs_err[v_ind, u_ind] # type: ignore
                coff_err_mat[ind]   = coff_err[cut_off_ind,:] # type: ignore

        # Return flattened outputs to original shape
        wave_dop        = wave_dop.reshape(shp_in)
        wnd_u           = wnd_u.reshape(shp_in[:2])
        wnd_v           = wnd_v.reshape(shp_in[:2])
        j1amat          = np.reshape(j1amat,shp_in[:2])
        j1bmat          = np.reshape(j1bmat,shp_in[:2])
        j1d0mat         = np.reshape(j1d0mat,shp_in[:2])
        u0_err_mat      = np.reshape(u0_err_mat,shp_in[:2])
        v0_err_mat      = np.reshape(v0_err_mat,shp_in[:2])
        nrcs_err_mat    = np.reshape(nrcs_err_mat,shp_in[:3])
        macs_err_mat    = np.reshape(macs_err_mat,shp_in[:3])
        coff_err_mat    = np.reshape(coff_err_mat,shp_in[:3])

        l2_out = {
            'wnd_u': wnd_u,
            'wnd_v': wnd_v,
            'wave_dop': wave_dop,
            'j1a': j1amat,
            'j1b': j1bmat,
            'j1d0': j1d0mat,
            'u0_err': u0_err_mat,
            'v0_err': v0_err_mat,
            'nrcs_err': nrcs_err_mat,
            'macs_err': macs_err_mat,
            'coff_err': coff_err_mat,
        }
        
        if pol == 'dual' and pyramid_ind == 2:
            l2_out['wb_tsc']    = wb_tsc # type:ignore
            l2_out['err_flag']  = err_flag # type:ignore

        return l2_out

    def tscv(
        self, 
        dca_radar, 
        dca_fwd,
        s1_weight = 1,
        weighted = True,
        sigma_dca = None,
        cov_geo = None
    ):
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
            
        wl              = cnst.c / self.f0
        inc_m_r_        = (self.obs_geo_a.inc_m)
        inc_b_a_r_      = (self.obs_geo_a.inc_b)
        inc_b_b_r_      = (self.obs_geo_b.inc_b)
        bist_ang_a_r_   = (self.obs_geo_a.bist_ang)
        bist_ang_b_r_   = (self.obs_geo_b.bist_ang)
        
        if type(inc_m_r_) is np.ndarray:
            inc_m_r         = inc_m_r_
            inc_b_a_r       = inc_b_a_r_
            bist_ang_a_r    = bist_ang_a_r_
            inc_b_b_r       = inc_b_b_r_
            bist_ang_b_r    = bist_ang_b_r_
        else:
            inc_m_r         = np.array(inc_m_r_)
            inc_b_a_r       = np.array(inc_b_a_r_)
            bist_ang_a_r    = np.array(bist_ang_a_r_)
            inc_b_b_r       = np.array(inc_b_b_r_)
            bist_ang_b_r    = np.array(bist_ang_b_r_)
            
            if dca_radar.ndim == 2:
                inc_m_r         = inc_m_r.reshape((1, 1))
                inc_b_a_r       = inc_b_a_r.reshape((1, 1))
                bist_ang_a_r    = bist_ang_a_r.reshape((1, 1))
                inc_b_b_r       = inc_b_b_r.reshape((1, 1))
                bist_ang_b_r    = bist_ang_b_r.reshape((1, 1))
                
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
                cov = np.zeros(dca_radar.shape + (3,))
            else:
                cov = np.zeros(dca_radar.shape + (2,))
            for i_s in range(cov.shape[-1]):
                cov[..., i_s, i_s] = (sigma_dca[..., i_s])**2 # type: ignore
            if not (cov_geo is None):
                cov = cov + cov_geo
            W = np.linalg.inv(cov)
            b = pseudo_weighted_inverse(a, W)
        
        else:
            # Pseudo inverse of a
            b = np.linalg.pinv(a)

        d_dca = dca_radar - dca_fwd
        # To complete the hack... we also make the observation
        # smaller. s1_weight is set to 1 if we are doing a proper
        # weighting...
        d_dca[..., 0] = d_dca[..., 0] * np.sqrt(s1_weight)
        if d_dca.ndim > 1:
            tscv = np.einsum("...ij,...j->...i", b, d_dca)
        else:
            tscv = np.einsum("ij,j->i", b, d_dca)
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

def pseudo_weighted_inverse(A, W):
    AtW         = np.einsum('...ji,...jk->...ik', A, W)
    AtWA        = np.einsum('...ij,...jk->...ik', AtW, A)
    AtWA_inv    = np.linalg.inv(AtWA)
    Awpseudoi   = np.einsum('...ij,...jk->...ik', AtWA_inv, AtW)
    return Awpseudoi

def nan_gaussian_filter2(data, sigma, axes=(0,1)):
    mask = np.isfinite(data).astype(float)
    data_filled = np.nan_to_num(data, nan=0.0)

    num = gaussian_filter(data_filled, sigma=sigma, mode='nearest', axes=axes)
    den = gaussian_filter(mask,        sigma=sigma, mode='nearest', axes=axes)

    with np.errstate(invalid='ignore', divide='ignore'):
        result = num / den
        result[den == 0] = np.nan

    return result