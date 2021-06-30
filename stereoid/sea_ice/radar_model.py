__author__ = "Paco Lopez Dekker & Marcel Kleinherenbrink"
__email__ = "F.LopezDekker@tudeft.nl & Marcel Kleinherenbrink"

import os
import numpy as np
from netCDF4 import Dataset
from matplotlib import pyplot as plt
import drama.utils as drtls
from drama.performance.sar import calc_aasr, calc_nesz, RASR, pattern, AASRdata, NESZdata, SARModeFromCfg
from stereoid.sea_ice import ATIPerf, DCAPerf


class ObsGeo(object):
    def __init__(self, inc_m, inc_b, bist_ang, swth_geo=None, ascending=True):
        self.swth_geo = swth_geo
        self.ascending = ascending
        self.inc_b = inc_b
        self.bist_ang = bist_ang
        self.inc_m = inc_m

    @classmethod
    def from_swath_geo(cls, inc_m, swath_geo, ascending=True):
        inc_m_r = np.radians(inc_m)
        inc_b = np.degrees(swath_geo.inc2slave_inc(inc_m_r, ascending=ascending))
        bist_ang = np.degrees(swath_geo.inc2bist_ang_az(inc_m_r, ascending=ascending))
        return cls(inc_m, inc_b, bist_ang, swath_geo, ascending)

    @property
    def inc_m(self):
        return self.__inc_m

    @inc_m.setter
    def inc_m(self, inc_m):
        self.__inc_m = inc_m
        if self.swth_geo is not None:
            inc_m_r = np.radians(inc_m)
            self.inc_b = np.degrees(self.swth_geo.inc2slave_inc(inc_m_r, ascending=self.ascending))
            self.bist_ang = np.degrees(self.swth_geo.inc2bist_ang_az(inc_m_r, ascending=self.ascending))


class RadarModel(object):
    def __init__(self, shp, obs_geo, sentinel_fls, dual_fls, ati_fls, b_ati=4.5, b_cross=0, prod_res=2e3):
        self.shp = shp
        self.obs_geo = obs_geo
        self.b_ati = b_ati
        self.b_cross = b_cross
        self.s1_nesz = NESZdata.from_file(sentinel_fls["nesz"])
        self.ati_nesz = NESZdata.from_file(ati_fls["nesz"])
        self.dual_nesz = NESZdata.from_file(dual_fls["nesz"])
        self.ati_perf = None
        self.dca_perf = None
        self.s1_dca_perf = None
        self.txname = sentinel_fls["txname"]
        self.rx_dual_name = dual_fls["rxname"]
        self.rx_ati_name = ati_fls["rxname"]
        self.prod_res = prod_res

    @property
    def prod_res(self):
        return self.__prod_res

    @prod_res.setter
    def prod_res(self, prod_res):
        self.__prod_res = prod_res
        self.ati_perf = ATIPerf(self.ati_nesz, self.b_ati, prod_res)
        self.dca_perf = DCAPerf(self.dual_nesz, self.b_ati, prod_res,
                                tx_name=self.txname, rx_name=self.rx_dual_name)
        self.s1_dca_perf = DCAPerf(self.s1_nesz, self.b_ati, prod_res,
                                   tx_name=self.txname, rx_name=self.txname)

    # computes noise for the nrcs, dca and ph
    def add_errors(self, nrcs_v, dca_v, ph_v, noise=True, az_res=20, grg_res=5):
        # if you want noise, you can get it
        if noise:
            # noise for Doppler centroid anomaly in three directions (H1,Sentinel,H2)
            # incidence angle has to be changed for the STEREOIDs
            #s_dop = self.dca_perf.sigma_dop(self.obs_geo.inc_m, nrcs_v[:,:,0])
            #dca_v[:,:,0] = dca_v[:,:,0] + s_dop * np.random.randn(self.shp[0],self.shp[1])
            #s_dop = self.s1_dca_perf.sigma_dop(self.obs_geo.inc_m, nrcs_v[:,:,1])
            #dca_v[:,:,1] = dca_v[:,:,1] + s_dop * np.random.randn(self.shp[0],self.shp[1])
            #s_dop = self.dca_perf.sigma_dop(self.obs_geo.inc_m, nrcs_v[:,:,2])
            #dca_v[:,:,2] = dca_v[:,:,2] + s_dop * np.random.randn(self.shp[0],self.shp[1])

            # noise for phase difference in three directions
            # incidence angle is the master incidence angle?
            ph_vo=np.zeros(ph_v.shape)
            ph_n=np.zeros(ph_v.shape)
            s_ph = self.ati_perf.sigma_phase(self.obs_geo.inc_m, nrcs_v[:,:,0],self.b_cross,az_res=az_res,grg_res=grg_res)
            ph_vo[:,:,0] = ph_v[:,:,0] + s_ph * np.random.randn(self.shp[0],self.shp[1])
            ph_n[:,:,0] = s_ph * np.ones((self.shp[0],self.shp[1]))
            s_ph = self.ati_perf.sigma_phase(self.obs_geo.inc_m, nrcs_v[:,:,1],self.b_cross,az_res=az_res,grg_res=grg_res)
            ph_vo[:,:,1] = ph_v[:,:,1] + s_ph * np.random.randn(self.shp[0],self.shp[1])
            ph_n[:, :, 1] = s_ph * np.ones((self.shp[0], self.shp[1]))
            s_ph = self.ati_perf.sigma_phase(self.obs_geo.inc_m, nrcs_v[:,:,2],self.b_cross,az_res=az_res,grg_res=grg_res)
            ph_vo[:,:,2] = ph_v[:,:,2] + s_ph * np.random.randn(self.shp[0],self.shp[1])
            ph_n[:, :, 2] = s_ph * np.ones((self.shp[0], self.shp[1]))

            # noise for nrcs
            # FIXME: does nothing special at the moment (should be the NESZ + averaged speckle)
            s_nrcs=0.5
            nrcs_vo = np.zeros( ph_v.shape )
            nrcs_vo[:,:,0] = nrcs_v[:,:,0] + s_nrcs * np.random.randn(self.shp[0],self.shp[1])
            s_nrcs=0.5
            nrcs_vo[:,:,1] = nrcs_v[:,:,1] + s_nrcs * np.random.randn(self.shp[0],self.shp[1])
            s_nrcs=0.5
            nrcs_vo[:,:,2] = nrcs_v[:,:,2] + s_nrcs * np.random.randn(self.shp[0],self.shp[1])

        return nrcs_vo, dca_v, ph_vo, ph_n

    # computes noise for the nrcs, dca and ph
    def add_errors_XTI(self, nrcs_v, ph_v, noise=True):
        # if you want noise, you can get it
        if noise:

            # noise for phase difference in three directions
            # incidence angle has to be changed
            s_ph = self.ati_perf.sigma_phase(self.obs_geo.inc_m, nrcs_v,self.b_cross)
            ph_v = ph_v + s_ph * np.random.randn(self.shp[0],self.shp[1])

            # noise for nrcs
            # does nothing at the moment

        return nrcs_v, ph_v


