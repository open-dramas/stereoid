__author__ = "Marcel Kleinherenbrink"
__email__ = "m.kleinherenbrink@tudelft.nl"

import os
import numpy as np
from netCDF4 import Dataset
from drama import constants as const
import drama.utils as drtls
from drama.io import cfg as cfg
from matplotlib import pyplot as plt
# from stereoid.oceans import ObsGeo
# import xarray as xr
from pygeodesy.sphericalNvector import LatLon


class RetrievalModel( object ):
    def __init__( self, shp, mult_x, mult_y, obs_geo_a, ons_geo_b, par_file ):
        self.shp = shp
        self.mult_x = mult_x
        self.mult_y = mult_y
        self.par_file = par_file
        self.obs_geo_a = obs_geo_a
        self.obs_geo_b = obs_geo_b

    @property
    def shp_mult( self ):
        return (np.floor( self.shp[ 0 ] / self.mult_x ).astype( np.int64 ),
                np.floor( self.shp[ 1 ] / self.mult_y ).astype( np.int64 ))

    @shp_mult.setter
    def shp_mult( self, shp_mult ):
        self.__shp_mult = shp_mult

    @property
    def par_file( self ):
        return self.__par_file

    @par_file.setter
    def par_file( self, par_file ):
        self.__par_file = par_file

    # convert velocities to East - North
    def convert2EastNorth( self, u_a, v_c, lon, lat ):
        # u and v are the along- and across-track velocities, respectively.
        # lon and lat are grids

        # this conversion should be the opposite to the one in the scene generator

        # first compute bearing
        # bearing (we just use a single bearing at the center of the grid, it will not vary much)
        # over 20 km along-track, we see variations of 3 degrees maximum, so 1.5 degrees maximum difference
        shp_m = lon.shape
        y_m = int( shp_m[ 0 ] / 2 );
        x_m = int( shp_m[ 1 ] / 2 )
        p1 = LatLon( lat[ y_m, x_m ], lon[ y_m ][ x_m ] )
        p2 = LatLon( lat[ y_m + 1, x_m ], lon[ y_m + 1 ][ x_m ] )
        b = p1.initialBearingTo( p2 )
        b_r = np.deg2rad( b )

        # compute velocity vector in North-East
        v_n = np.cos( b_r ) * u_a - np.sin( b_r ) * v_c
        v_e = np.sin( b_r ) * u_a + np.cos( b_r ) * v_c

        return v_e, v_n  # output is East and North velocity

    # multilook
    def multilook( self, phase, nos ):
        # we say the phase, but it could be any other input (dca, amplitude, etc.)
        # nos is the number of swaths
        if nos > 1:
            # multilooked phase
            mult_phase = np.zeros( (self.shp_mult[ 0 ], self.shp_mult[ 1 ], nos) )

            # loop through swaths
            for i in range( 0, nos ):

                # loop through azimuth (this and loop through ground range is not necessary if you convolve the swath with a
                # box-car filter)
                for j in range( 0, self.shp_mult[ 0 ] ):
                    for k in range( 0, self.shp_mult[ 1 ] ):  # loop through ground range
                        mult_phase[ j, k, i ] = np.median(
                            phase[ j * self.mult_x:(j + 1) * self.mult_x, k * self.mult_y:(k + 1) * self.mult_y, i ] )

        if nos == 1:
            # multilooked phase
            mult_phase = np.zeros( (self.shp_mult[ 0 ], self.shp_mult[ 1 ]) )

            # loop through azimuth (this and loop through ground range is not necessary if you convolve the swath with a
            # box-car filter)
            for j in range( 0, self.shp_mult[ 0 ] ):
                for k in range( 0, self.shp_mult[ 1 ] ):  # loop through ground range
                    mult_phase[ j, k ] = np.median(
                        phase[ j * self.mult_x:(j + 1) * self.mult_x, k * self.mult_y:(k + 1) * self.mult_y ] )

        return mult_phase

    # surface velocity from dca
    def vel_dca( self, dca, inc_m, inc_b, bist_ang ):
        v_gr = 0

        return v_gr  # return surface velocity in the range direction

    # surface velocity from ati
    # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
    # this is not necessarily the case, so we should adjust this later
    # def vel_ati(self,phase,inc_m,inc_b,bist_ang):
    # get some settings
    # cfgdata = cfg.ConfigFile(drtls.get_par_file(self.par_file))

    # effective angle
    # bist_eff=np.deg2rad(bist_ang)/2
    # inc_eff=np.deg2rad(inc_m+inc_b)/2

    # phase change in the ground direction
    # phase_g=phase/np.sin(inc_eff)/np.cos(bist_eff)

    # compute distance covered by ground in dt
    # f = cfgdata.sar.f0
    # c = const.c
    # lambda_s1 = c / f # wavelength
    # d=phase_g/(2*np.pi)*lambda_s1/2

    # time between acquisitions (ati)
    # az_ba = cfgdata.airbus_ati_rx.azimuth_spacing*2
    # V = np.sqrt(const.gm_earth / (cfgdata.orbit.Horb + const.r_earth)) # satellite velocity
    # dt = az_ba / V / 2

    # surface velocity in effective bistatic direction
    # v_gr=d/dt

    # return v_gr # return surface velocity in the range direction

    # directional velocity ati (if in Stereo formation)
    # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
    # this is not necessarily the case, so we should adjust this later
    def vel_vec_ati( self, phase ):

        # constants
        cfgdata = cfg.ConfigFile( drtls.get_par_file( self.par_file ) )
        f = cfgdata.sar.f0
        c = const.c
        az_ba = cfgdata.airbus_ati_rx.azimuth_spacing
        V = np.sqrt( const.gm_earth / (cfgdata.orbit.Horb + const.r_earth) )

        # first get the ground velocities
        # v_gr=self.vel_ati(phase,self.obs_geo.inc_m,self.obs_geo.inc_b,self.obs_geo.bist_ang)

        # in a perfect stereo formation we will find very simple equations
        # bist_eff=np.deg2rad(self.obs_geo.bist_ang)/2
        bist = ( self.obs_geo_a.bist_ang )
        inc_sl = ( self.obs_geo_a.inc_b )
        inc_ma = ( self.obs_geo_a.inc_m )
        # bist = np.arccos( np.sin( inc_ma ) / (
        #             1 / np.cos( bist ) * np.sin( inc_sl )) )  # approximation of the ground projected bistatic angle

        # velocities
        # v=-(v_gr[:,:,0]+v_gr[:,:,2])/(2*np.cos(bist_eff)) # approximation
        # u=(v_gr[:,:,0]-v_gr[:,:,2])/(2*np.sin(bist_eff)) # approximation
        dt = az_ba / V / 2
        v = -(phase[ :, :, 0 ] + phase[ :, :, 2 ]) / (
                    2 * (np.sin( inc_ma ) + np.sin( inc_sl ) * np.cos( bist ))) * c / f / (2 * np.pi * dt)
        u = (phase[ :, :, 0 ] - phase[ :, :, 2 ]) / (2 * (np.sin( inc_sl ) * np.sin( bist ))) * c / f / (2 * np.pi * dt)

        return u, v  # return surface velocity vector (azimuth, cross-track)

        # directional velocity ati (if in Stereo formation)
        # in the Stereo formation it is assumed that the bistatic and incidence angles are the same
        # this is not necessarily the case, so we should adjust this later

    # this is old, it should be updated
    # def vel_vec_dca(self, dca):
    # first get the ground velocities
    # v_gr = self.vel_dca(dca, self.obs_geo.inc_m, self.obs_geo.inc_b, self.obs_geo.bist_ang)

    # in a perfect stereo formation we will find very simple equations
    # bist_eff = np.deg2rad(self.obs_geo.bist_ang) / 2

    # velocities
    # u = -(v_gr[:, :, 0] + v_gr[:, :, 2]) / (2 * np.cos(bist_eff))
    # v = (v_gr[:, :, 0] - v_gr[:, :, 2]) / (2 * np.sin(bist_eff))

    # return u, v  # return surface velocity vector (azimuth, cross-track)

    # get height from single-pass xti phase
    '''
    def height_xti( self, phase, inc_m, inc_b, bist_ang, b_cross ):

        # get some settings
        cfgdata = cfg.ConfigFile( drtls.get_par_file( self.par_file ) )

        # compute effective bistatic angle
        bist = np.deg2rad( bist_ang )
        inc_sl = np.deg2rad( inc_b )
        inc_ma = np.deg2rad( inc_m )
        bist = np.arccos( np.sin( inc_ma ) / (
                    1 / np.cos( bist ) * np.sin( inc_sl )) )  # approximation of the ground projected bistatic angle

        # some equations to compute dca
        f = cfgdata.sar.f0
        c = const.c
        la = c / f  # wavelength

        # some approximations, we compute everything relative to a flat surface
        # this will not matter anyway, because we are interested in the relative change with respect to the surface
        # everything is based on the presentation of Francesco de Zan, 2012 in Estonia
        # only corrections for the bistatic geometry applied

        # approximate satellite altitude
        H = cfgdata.orbit.Horb * 1.0  # approximate satellite altitude (remove hardcoded sometime)

        # baseline roll angle cross-track
        alpha = np.deg2rad( 0 )

        # we use some local flat-surface ranges for the approximations (we also assume that h is small)
        r1 = np.ones( phase.shape ) * H / np.cos( inc_sl )

        # effective baseline is in the direction of the pixel (only the range towards the receivers matter)
        B = b_cross*1.0  # * np.cos(bist) + ....

        # compute range difference
        dr = phase / 2 / np.pi * la

        # compute the 'incidence angle' theta
        theta = alpha - np.pi / 2 + np.arccos( (r1 ** 2 + B ** 2 - (r1 + dr) ** 2) / (2 * r1 * B) )

        # compute height
        h = H - r1 * np.cos( theta )

        return h

    # get height from single-pass xti phase using height of ambiguity
    def height_xti_hoa( self, phase, inc_m, inc_b, bist_ang, b_cross ):
        # get some settings
        cfgdata = cfg.ConfigFile( drtls.get_par_file( self.par_file ) )

        # compute effective bistatic angle
        bist = np.deg2rad( bist_ang )
        inc_sl = np.deg2rad( inc_b )
        inc_ma = np.deg2rad( inc_m )
        bist = np.arccos( np.sin( inc_ma ) / (
                1 / np.cos( bist ) * np.sin( inc_sl )) )  # approximation of the ground projected bistatic angle

        # some equations to compute dca
        f = cfgdata.sar.f0
        c = const.c
        la = c / f  # wavelength

        # effective cross-track baseline
        B = b_cross*1.0

        # baseline "roll angle cross-track"
        alpha = np.deg2rad( 0 )

        # approximate satellite altitude
        H = cfgdata.orbit.Horb * 1.0

        # we use some local flat-surface ranges for the approximations (we also assume that h is small)
        r1 = np.ones( phase.shape ) * H / np.cos( inc_sl )

        # height of ambiguity
        ha = -la * r1 * np.sin( inc_sl ) / (B * np.cos( inc_sl - alpha ))
        print( ha )

        # height
        h = phase / (2 * np.pi) * ha

        return h
        '''
