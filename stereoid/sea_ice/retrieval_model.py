__author__ = "Marcel Kleinherenbrink"
__email__ = "m.kleinherenbrink@tudelft.nl"

import os
import numpy as np
from netCDF4 import Dataset
from drama import constants as const
import drama.utils as drtls
from drama.io import cfg as cfg
from matplotlib import pyplot as plt
from stereoid.oceans import ObsGeo
import xarray as xr


class RetrievalModel(object):
    def __init__(self, shp, mult_x, mult_y, obs_geo, par_file):
        self.shp = shp
        self.mult_x = mult_x
        self.mult_y = mult_y
        self.par_file = par_file
        self.obs_geo = obs_geo

    @property
    def shp_mult(self):
        return (np.floor(self.shp[0]/self.mult_x).astype(np.int64),np.floor(self.shp[1]/self.mult_y).astype(np.int64))

    @shp_mult.setter
    def shp_mult(self, shp_mult):
        self.__shp_mult = shp_mult

    @property
    def par_file(self):
        return self.__par_file

    @par_file.setter
    def par_file(self, par_file):
        self.__par_file = par_file

    # multilook
    def multilook(self,phase,nos):
        # we say the phase, but it could be any other input (dca, amplitude, etc.)
        # nos is the number of swaths
        if nos > 1:
            # multilooked phase
            mult_phase=np.zeros((self.shp_mult[0],self.shp_mult[1],nos))

            # loop through swaths
            for i in range(0,nos):

                # loop through azimuth (this and loop through ground range is not necessary if you convolve the swath with a
                # box-car filter)
                for j in range(0,self.shp_mult[0]):
                    for k in range(0,self.shp_mult[1]): # loop through ground range
                        mult_phase[j,k,i]=np.mean(phase[j*self.mult_x:(j+1)*self.mult_x, k*self.mult_y:(k+1)*self.mult_y,i])

        if nos == 1:
            # multilooked phase
            mult_phase = np.zeros((self.shp_mult[0], self.shp_mult[1]))

            # loop through azimuth (this and loop through ground range is not necessary if you convolve the swath with a
            # box-car filter)
            for j in range(0,self.shp_mult[0]):
                for k in range(0,self.shp_mult[1]): # loop through ground range
                    mult_phase[j,k]=np.mean(phase[j*self.mult_x:(j+1)*self.mult_x, k*self.mult_y:(k+1)*self.mult_y])


        return mult_phase

    # surface velocity from dca
    def vel_dca(self,dca,inc_m,inc_b,bist_ang):
        v_gr=0

        return v_gr # return surface velocity in the range direction

    # surface velocity from ati
    # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
    # this is not necessarily the case, so we should adjust this later
    def vel_ati(self,phase,inc_m,inc_b,bist_ang):
        # get some settings
        cfgdata = cfg.ConfigFile(drtls.get_parFile(self.par_file))

        # effective angle
        bist_eff=np.deg2rad(bist_ang)/2
        inc_eff=np.deg2rad(inc_m+inc_b)/2

        # phase change in the ground direction
        phase_g=phase/np.sin(inc_eff)/np.cos(bist_eff)

        # compute distance covered by ground in dt
        f = cfgdata.sar.f0
        c = const.c
        lambda_s1 = c / f # wavelength
        d=phase_g/(2*np.pi)*lambda_s1/2

        # time between acquisitions (ati)
        az_ba = cfgdata.airbus_ati_rx.azimuth_spacing*2
        V = np.sqrt(const.gm_earth / (cfgdata.orbit.Horb + const.r_earth)) # satellite velocity
        dt = az_ba / V / 2

        # surface velocity in effective bistatic direction
        v_gr=d/dt

        return v_gr # return surface velocity in the range direction

    # directional velocity ati (if in Stereo formation)
    # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
    # this is not necessarily the case, so we should adjust this later
    def vel_vec_ati(self,phase):

        # first get the ground velocities
        v_gr=self.vel_ati(phase,self.obs_geo.inc_m,self.obs_geo.inc_b,self.obs_geo.bist_ang)

        # in a perfect stereo formation we will find very simple equations
        bist_eff=np.deg2rad(self.obs_geo.bist_ang)/2

        # velocities
        v=-(v_gr[:,:,0]+v_gr[:,:,2])/(2*np.cos(bist_eff))
        u=(v_gr[:,:,0]-v_gr[:,:,2])/(2*np.sin(bist_eff))

        return u,v # return surface velocity vector (azimuth, cross-track)

        # directional velocity ati (if in Stereo formation)
        # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
        # this is not necessarily the case, so we should adjust this later
    def vel_vec_dca(self, dca):
        # first get the ground velocities
        v_gr = self.vel_dca(dca, self.obs_geo.inc_m, self.obs_geo.inc_b, self.obs_geo.bist_ang)

        # in a perfect stereo formation we will find very simple equations
        bist_eff = np.deg2rad(self.obs_geo.bist_ang) / 2

        # velocities
        u = -(v_gr[:, :, 0] + v_gr[:, :, 2]) / (2 * np.cos(bist_eff))
        v = (v_gr[:, :, 0] - v_gr[:, :, 2]) / (2 * np.sin(bist_eff))

        return u, v  # return surface velocity vector (azimuth, cross-track)