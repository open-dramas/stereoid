__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

import os

import numpy as np
import xarray as xr
from matplotlib import pyplot as plt
from netCDF4 import Dataset
from scipy.ndimage import map_coordinates as spmp

import drama.utils as drtls


def ind_clip(ind, n):
    if type(ind) is np.ndarray:
        ind = np.where(ind > 0, ind, 0)
        ind = np.where(ind > (n - 1), n - 1, ind)
        return ind
    else:
        if ind < 0:
            return 0
        elif ind > (n - 1):
            return n - 1
        else:
            return ind


class FwdModelRIM(object):
    def __init__(
        self,
        nrcs_data,
        dop_data,
        imacs_data,
        cutoff_data,
        daz=2,
        dinc=0.5,
        dspd=0.5,
        duvec=0.25,
        stereo=True,
        sigma_nrcs_db=0.1,
        sigma_isv=0.025e-3,
        sigma_dca=1,
        pol_hack=1,
        model="RIM",
        normalise_imacs=False,
    ):
        """

        :param filename:
        :param daz: Azimuth resolution of LUT
        :param dinc: Incident angle resolution of LUT
        """
        self.fwdm_type      = model
    
        self.fwd_ds         = nrcs_data
        self.fwd_dop_ds     = dop_data
        self.fwd_imacs      = imacs_data  
        self.fwd_cut_off    = cutoff_data  
              
        self.stereo         = stereo
        
        self.wspeedv        = self.fwd_ds.wind_norm.values
        self.wdirv          = self.fwd_ds.wind_direction.values
        self.incv           = self.fwd_ds.incidence.values
        self.wspd_min       = self.wspeedv.min()
        self.wspd_step      = self.wspeedv[1] - self.wspeedv[0]
        self.wdir_min       = self.wdirv.min()
        self.wdir_step      = self.wdirv[1] - self.wdirv[0]
        self.inc_min        = self.incv.min()
        self.inc_step       = self.incv[1] - self.incv[0]
        self.waveagev       = self.fwd_ds.iwa.values
        self.nrcsm          = self.fwd_ds

        self.dop_wspeedv    = self.fwd_dop_ds.wind_norm.values
        self.dop_wdirv      = self.fwd_dop_ds.wind_direction.values
        self.dop_incv       = self.fwd_dop_ds.incidence.values
        self.dop_wspd_min   = self.dop_wspeedv.min()
        self.dop_wspd_step  = self.dop_wspeedv[1] - self.dop_wspeedv[0]
        self.dop_wdir_min   = self.dop_wdirv.min()
        self.dop_wdir_step  = self.dop_wdirv[1] - self.dop_wdirv[0]
        self.dop_inc_min    = self.dop_incv.min()
        self.dop_inc_step   = self.dop_incv[1] - self.incv[0]
        self.dop_waveagev   = self.fwd_dop_ds.iwa.values
        self.dcam           = self.fwd_dop_ds
        # FIXME: since this is absent I just make it up, assuming 1 m/s std
        self.dca_stdm       = np.zeros_like(self.dcam) + 2 / 0.054

        self.imacs_wspeedv      = self.fwd_imacs.wind_norm.values
        self.imacs_wdirv        = self.fwd_imacs.wind_direction.values
        self.imacs_incv         = self.fwd_imacs.incidence.values
        self.imacs_wspd_min     = self.imacs_wspeedv.min()
        self.imacs_wspd_step    = self.imacs_wspeedv[1] - self.imacs_wspeedv[0]
        self.imacs_wdir_min     = self.imacs_wdirv.min()
        self.imacs_wdir_step    = self.imacs_wdirv[1] - self.imacs_wdirv[0]
        self.imacs_inc_min      = self.imacs_incv.min()
        self.imacs_inc_step     = self.imacs_incv[1] - self.incv[0]
        self.imacs_waveagev     = self.fwd_imacs.iwa.values

        if normalise_imacs == False:
            self.imacsm = self.fwd_imacs
            
        else:
            self.imacsm = self.fwd_imacs/np.max(self.fwd_imacs)

        self.cut_off_wspeedv    = self.fwd_cut_off.wind_norm.values
        self.cut_off_wdirv      = self.fwd_cut_off.wind_direction.values
        self.cut_off_incv       = self.fwd_cut_off.incidence.values
        self.cut_off_wspd_min   = self.cut_off_wspeedv.min()
        self.cut_off_wspd_step  = self.cut_off_wspeedv[1] - self.cut_off_wspeedv[0]
        self.cut_off_wdir_min   = self.cut_off_wdirv.min()
        self.cut_off_wdir_step  = self.cut_off_wdirv[1] - self.cut_off_wdirv[0]
        self.cut_off_inc_min    = self.cut_off_incv.min()
        self.cut_off_inc_step   = self.cut_off_incv[1] - self.incv[0]
        self.cut_off_waveagev   = self.fwd_cut_off.iwa.values
        self.cutoffm            = self.fwd_cut_off

        # Geophysical noise model
        self.sigma_nrcs_db  = sigma_nrcs_db
        self.sigma_isv      = sigma_isv
        self.sigma_dca      = sigma_dca
        
        # Make cartesian
        self.wcrt_step = duvec
        self.__lut_pol2cart(dinc, order=3)
        
        # Resample
        self.__lut_resample(daz, dinc, dspd)
        
        # Set inc to smallest in LUT
        self.inc = 0
        
        # Set wave age to the mean value in LUT
        self.waveage = self.waveagev.mean()


    def __lut_pol2cart(self, dinc, order=3):
        
        u_max       = self.wspeedv.max()
        nu          = int(2 * np.ceil(u_max / self.wcrt_step))
        self.w_u    = np.linspace(-u_max, u_max, nu)
        self.w_v    = self.w_u.copy()
        
        # "x" and "y" are numpy arrays with the desired cartesian coordinates
        # we make a meshgrid with them
        ug, vg = np.meshgrid(self.w_u, self.w_v)

        # Now that we have the ug and vg coordinates of each point in the output plane
        # we can calculate their corresponding theta and range
        wdir = np.degrees(np.arctan2(vg, ug)).ravel()
        wspd = (np.sqrt(vg ** 2 + ug ** 2)).ravel()

        # Negative angles are corrected
        wdir[wdir < 0]  = 360 + wdir[wdir < 0]

        # Using the known theta and range steps, the coordinates are mapped to
        # those of the data grid
        nrcs_wdir       = wdir / self.wdir_step + 2
        nrcs_wspd       = (wspd - self.wspd_min) / self.wspd_step
        dop_wdir        = wdir / self.dop_wdir_step + 2
        dop_wspd        = (wspd - self.dop_wspd_min) / self.dop_wspd_step
        imacs_wdir      = wdir / self.imacs_wdir_step + 2
        imacs_wspd      = (wspd - self.imacs_wspd_min) / self.imacs_wspd_step
        cut_off_wdir    = wdir / self.cut_off_wdir_step + 2
        cut_off_wspd    = (wspd - self.cut_off_wspd_min) / self.cut_off_wspd_step

        # An array of polar coordinates is created stacking the previous arrays
        nrcs_coords     = np.vstack((nrcs_wdir, nrcs_wspd))
        dop_coords      = np.vstack((dop_wdir, dop_wspd))
        imacs_coords    = np.vstack((imacs_wdir, imacs_wspd))
        cut_off_coords  = np.vstack((cut_off_wdir, cut_off_wspd))
        
        # Initialize cartesian outputs
        shpin               = self.nrcsm.shape
        shpout              = (self.nrcsm.sat.shape[0], self.nrcsm.pol.shape[0], self.nrcsm.iwa.shape[0], self.nrcsm.incidence.shape[0], nu, nu)
        self.nrcs_crt       = xr.DataArray(
                                data=np.zeros(shpout),
                                coords=dict(
                                    sat=self.nrcsm.sat.values,
                                    pol=self.nrcsm.pol.values,
                                    iwa=self.nrcsm.iwa.values,
                                    incidence=self.nrcsm.incidence.values,
                                    w_v=self.w_v,
                                    w_u=self.w_u
                                    )
                                )
        self.dca_crt        = xr.zeros_like(self.nrcs_crt)
        self.imacs_crt      = xr.zeros_like(self.nrcs_crt,dtype=np.complex128)
        self.cut_off_crt    = xr.zeros_like(self.nrcs_crt)
        
        # Loop over all variables, interpolate and convert to cartesian
        for sat in self.nrcsm.sat:
            for pol in self.nrcsm.pol:
                for iwa in self.nrcsm.iwa:
                    for inc in self.nrcsm.incidence:
                        
                        # NRCS
                        # To avoid holes in the 360º - 0º boundary, the last few angles copied in the begining
                        polar_nrcs = np.vstack((
                            self.nrcsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            self.nrcsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            self.nrcsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_nrcs,nrcs_coords,order=order,mode="constant",cval=np.nan)
                        self.nrcs_crt.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))

                        # Doppler
                        # FIXME: This shouldnt be called 'dca'
                        polar_dop = np.vstack((
                            self.dcam.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            self.dcam.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            self.dcam.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_dop,dop_coords,order=order,mode="constant",cval=np.nan)
                        self.dca_crt.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))

                        # IMACS
                        polar_imacs = np.vstack((
                            self.imacsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            self.imacsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            self.imacsm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp_r = spmp(np.real(polar_imacs),imacs_coords,order=order,mode="constant",cval=np.nan)
                        tmp_i = spmp(np.imag(polar_imacs),imacs_coords,order=order,mode="constant",cval=np.nan)
                        self.imacs_crt.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp_r.reshape((nu, nu)) + 1j*tmp_i.reshape((nu, nu))

                        # Cut-off
                        polar_cutoff = np.vstack((
                            self.cutoffm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(-3,-1)).to_numpy(),
                            self.cutoffm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).to_numpy(),
                            self.cutoffm.sel(sat=sat,pol=pol,iwa=iwa,incidence=inc).isel(wind_direction=slice(1,3)).to_numpy()
                        ))
                        tmp = spmp(polar_cutoff,cut_off_coords,order=order,mode="constant",cval=np.nan)
                        self.cut_off_crt.loc[{'sat': sat,'pol': pol,'iwa':iwa,'incidence':inc}] = tmp.reshape((nu, nu))
                        
        # Incidence angle interpolation
        ninc             = int(np.ceil((self.incv.max() - self.incv.min()) / dinc))
        nincv            = np.linspace(self.incv.min(), self.incv.max(), ninc + 1)
        dinc             = nincv[1] - nincv[0]
        self.nrcs_crt    = self.nrcs_crt.interp(incidence=nincv)
        self.dca_crt     = self.dca_crt.interp(incidence=nincv)
        self.imacs_crt   = self.imacs_crt.interp(incidence=nincv)
        self.cut_off_crt = self.cut_off_crt.interp(incidence=nincv)


    def __lut_resample(self, daz, dinc, dspd):
        """
        Upsample LUT in winddir, windspd and inc dimensions.

        :param data:
        :param daz: azimuth resolution
        :return:
        """

        # Interpolate in wind direction
        naz             = int(np.floor(360 / daz))
        daz             = 360 / naz
        nwdirv          = np.arange(naz) * daz
        indout          = nwdirv / self.wdir_step
        indout_dop      = nwdirv / self.dop_wdir_step
        # self.nrcsm      = drtls.linresample(self.nrcsm.values, indout, axis=4, circular=True)
        # self.dcam       = drtls.linresample(self.dcam.values, indout_dop, axis=4, circular=True)
        # self.dca_stdm   = drtls.linresample(self.dca_stdm.values, indout, axis=2, circular=True)
        self.nrcsm      = self.nrcsm.interp(wind_direction=nwdirv)
        self.dcam       = self.dcam.interp(wind_direction=nwdirv)
        self.wdirv      = nwdirv
        self.wdir_step  = daz

        # Incident angle interpolation
        ninc            = int(np.ceil((self.incv.max() - self.incv.min()) / dinc))
        nincv           = np.linspace(self.incv.min(), self.incv.max(), ninc + 1)
        dinc            = nincv[1] - nincv[0]
        indout          = (nincv - self.incv[0]) / self.inc_step
        # self.nrcsm      = drtls.linresample(self.nrcsm, indout, axis=3)
        # self.dcam       = drtls.linresample(self.dcam, indout, axis=3)
        self.nrcsm      = self.nrcsm.interp(incidence=nincv)
        self.dcam       = self.dcam.interp(incidence=nincv)
        self.dca_stdm   = drtls.linresample(self.dca_stdm, indout, axis=0)
        self.incv       = nincv
        self.inc_step   = dinc

        # Wind speed interpolation
        nspd            = int(np.ceil((self.wspeedv.max() - self.wspeedv.min()) / dspd))
        nwspeedv        = np.linspace(self.wspeedv.min(), self.wspeedv.max(), nspd + 1)
        dwspeed         = nwspeedv[1] - nwspeedv[0]
        indout          = (nwspeedv - self.wspeedv[0]) / self.wspd_step
        dop_indout      = (nwspeedv - self.dop_wspeedv[0]) / self.dop_wspd_step
        # self.nrcsm      = drtls.linresample(self.nrcsm, indout, axis=5)
        # self.dcam       = drtls.linresample(self.dcam, dop_indout, axis=5)
        self.nrcsm      = self.nrcsm.interp(wind_norm=nwspeedv)
        self.nrcsm      = self.nrcsm.interp(wind_norm=nwspeedv)
        self.dca_stdm   = drtls.linresample(self.dca_stdm, dop_indout, axis=2)
        self.wspeedv    = nwspeedv
        self.wspd_step  = dwspeed

    

    @property
    def inc(self):
        return self.__inc

    @inc.setter
    def inc(self, inc):
        self.__inc = inc
        self.inc_ind = np.abs(self.incv - inc).argmin()

    @property
    def waveage(self):
        return self.__waveage

    @waveage.setter
    def waveage(self, waveage):
        self.__waveage = waveage
        self.waveage_ind = np.abs(self.waveagev - waveage).argmin()

    def fwd(self, pol_ind, wspd, wdir0, incm, incb, bist_ang_az):
        incbeq = (incm + incb) / 2
        wdir0 = np.mod(wdir0, 360)
        # In this case the LUT already considers the bistatic angle
        wdirb1 = wdir0
        wdirb2 = wdir0

        wspd_ind = ind_clip(
            np.round((wspd - self.wspd_min) / self.wspd_step).astype(int),
            self.wspeedv.size,
        )
        incm_ind = ind_clip(
            np.round((incm - self.inc_min) / self.inc_step).astype(int),
            self.incv.size,
        )
        incb_ind = ind_clip(
            np.round((incbeq - self.inc_min) / self.inc_step).astype(int),
            self.incv.size,
        )
        wdir0_ind = np.mod(
            np.round((wdir0 - self.wdir_min) / self.wdir_step).astype(int),
            self.wdirv.size,
        )
        wdirb1_ind = np.mod(
            np.round((wdirb1 - self.wdir_min) / self.wdir_step).astype(int),
            self.wdirv.size,
        )
        wdirb2_ind = np.mod(
            np.round((wdirb2 - self.wdir_min) / self.wdir_step).astype(int),
            self.wdirv.size,
        )
        nrcs_o = [
            self.nrcsm[
                0,
                self.waveage_ind,
                pol_ind,
                wdir0_ind,
                wspd_ind,
                incm_ind,
            ]
        ]
        nrcs_o.append(
            self.nrcsm[
                1,
                self.waveage_ind,
                pol_ind,
                wdir0_ind,
                wspd_ind,
                incm_ind,
            ]
        )
        dca_o = [
            self.dcam[
                0,
                self.waveage_ind,
                pol_ind,
                wdir0_ind,
                wspd_ind,
                incm_ind,
            ]
        ]
        dca_o.append(
            self.dcam[
                1,
                self.waveage_ind,
                pol_ind,
                wdirb1_ind,
                wspd_ind,
                incm_ind,
            ]
        )
        
        if self.stereo:
            nrcs_o.append(
                self.nrcsm[
                    2,
                    self.waveage_ind,
                    pol_ind,
                    wdirb2_ind,
                    wspd_ind,
                    incm_ind,
                ]
            )
            dca_o.append(
                self.dcam[
                    2,
                    self.waveage_ind,
                    pol_ind,
                    wdirb2_ind,
                    wspd_ind,
                    incm_ind,
                ]
            )
           
        return (
            np.stack(nrcs_o, axis=-1),
            np.stack(dca_o, axis=-1),
            False,
        )

    def fwd_jacobian(self, incm):
        """Compute jacobian of fwd model for given monostatic incident angle.

        Parameters
        ----------
        incm : type
            Incident angle.

        Returns
        -------
        type
            Description of returned object.

        """
        incm_ind = ind_clip(
            np.round((incm - self.inc_min) / self.inc_step).astype(int),
            self.incv.size,
        )
        nrcs = self.nrcs_crt[:, self.waveage_ind, :, incm_ind, :, :]
        if self.stereo:
            nrcs = nrcs
        else:
            nrcs = nrcs[0:2]
        dca = self.dca_crt[:, self.waveage_ind, :, incm_ind, :, :]
        if self.stereo:
            dca = dca
        else:
            dca = dca[0:2]
        shpin = nrcs.shape
        shpout = (shpin[0], shpin[1], 2, shpin[2], shpin[3])
        jcn = np.zeros(shpout)
        jcd = np.zeros(shpout)
        jcn[:, :, 0, :, :], jcn[:, :, 1, :, :] = np.gradient(
            nrcs, self.wcrt_step, axis=(3, 2)  # self.wcrt_step,
        )
        jcd[:, :, 0, :, :], jcd[:, :, 1, :, :] = np.gradient(
            dca, self.wcrt_step, axis=(3, 2)  # self.wcrt_step,
        )
        return jcn, jcd


if __name__ == "__main__":
    # %%
    from stereoid.instrument import ObsGeo
    from stereoid.oceans import RetrievalModel

    datadir = "/Users/plopezdekker/Documents/WORK/STEREOID/DATA/Ocean"
    fname = "C_band_nrcs_dop_ocean_simulation.nc"
    fnameisv = "C_band_isv_ocean_simulation.nc"
    fname_s1 = "S1_VV.nc"
    fname_c1 = "s1_cs1_HH_200km"
    fold = Dataset(os.path.join(datadir, fname))
    fs1 = Dataset(os.path.join(datadir, fname_s1))
    # fisv = Dataset(os.path.join(datadir, fnameisv))
    # %%
    fwdm = FwdModel(
        datadir, os.path.join(datadir, fnameisv), dspd=2, duvec=0.5, model="SSAlin"
    )
    fwdm.nrcs_crt.shape
    fwdm.at_distance = 200e3
    fwdm.at_distance
    # %%
    plt.figure(figsize=(6, 6))
    plt.imshow(10 * np.log10(fwdm.nrcs_lut(0, cart=True)[0]), origin="lower")
    plt.colorbar()
    plt.figure(figsize=(6, 6))
    plt.imshow(10 * np.log10(fwdm.nrcs_lut(0, cart=True)[1]), origin="lower")
    plt.colorbar()
    # plt.figure()
    # plt.plot(fwdm.nrcs_crt[0, 1, 1, 10, :, 120])
    # plt.plot(fwdm.nrcs_crt[-1, 1, 1, 10, :, 120])
    # plt.figure()
    # plt.plot(fwdm.nrcsm[5, 1, 1, 10, :, 1])
    # fwdm.wspd_min
    # plt.figure()
    # plt.imshow(fwdm.isv_im_crt[1, 1, 0, :, :], origin='lower')
    # plt.colorbar()
    # %%
    jac_n, jac_d = fwdm.fwd_jacobian(35)
    jac_n.shape
    plt.figure(figsize=(6, 6))
    plt.imshow(jac_n[1, 0, 1, :, :], origin="lower")
    plt.colorbar()
    plt.figure(figsize=(6, 6))
    plt.imshow(jac_n[2, 0, 1, :, :], origin="lower")
    plt.colorbar()
    # %%
    fwdm.waveagev
    fwdm.isv_im
    # Now test
    incm = 35
    incb = 36
    bang = 40
    obsgeo = ObsGeo(incm, incb, bang)
    ret = RetrievalModel(fwdm, obsgeo)

    U = np.array([8, 7])
    Udir = np.array([90, 80])
    U = 8
    Udir = 20
    tnrcs, tdca, tisv = fwdm.fwd(0, U, Udir, incm, incb, bang)
    wspd, dca, j1a, j1b = ret.retrieval_1(
        tnrcs, tisv, dir0=None, sigma_nrcs_db=0.1, debug=True
    )
    plt.figure()
    plt.plot(j1a[:, 20], label="j1a")
    plt.plot(j1b[:, 20], label="j1b")
    plt.plot(j1a[:, 20] + j1b[:, 20], label="j1")
    plt.legend(loc=0)

    for ind in range(3):
        plt.figure()
        plt.imshow(ret.isv_im_lut[0, :, :, ind])

    kk = (1, 2)
    type(kk) in (list, tuple)
