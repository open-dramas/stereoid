__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import os
import numpy as np
from scipy.interpolate import griddata
from scipy.interpolate import interp2d
# from collections import namedtuple
from matplotlib import pyplot as plt
import drama.utils as drtls
from stereoid.sea_ice import read_nextsim as readsim



class SceneGenerator(object):
    def __init__(self, fwdm, shp, x_res, y_res, floe_dia=1500, floe_dist=1800, theta=0.1, fspd=2, fdir=45):
        self.shp = shp
        self.fwdm = fwdm
        self.x_res = x_res
        self.y_res = y_res
        self.floe_dia = floe_dia
        self.floe_dist = floe_dist
        self.theta = theta
        self.fspd = fspd
        self.fdir = fdir

    @property
    def floe_dia(self):
        return self.__floe_dia

    @floe_dia.setter
    def floe_dia(self, floe_dia):
        self.__floe_dia = floe_dia

    @property
    def floe_dist(self):
        return self.__floe_dist

    @floe_dist.setter
    def floe_dist(self, floe_dist):
        self.__floe_dist = floe_dist

    @property
    def theta(self):
        return self.__theta

    @theta.setter
    def theta(self, theta):
        self.__theta = theta

    @property
    def fspd(self):
        return self.__fspd

    @fspd.setter
    def fspd(self, fspd):
        self.__fspd = np.zeros(self.shp) + fspd

    @property
    def fdir(self):
        return self.__fdir

    @fdir.setter
    def fdir(self, fdir):
        self.__fdir = np.zeros(self.shp) + fdir

    # generate synthetic data
    def t1(self):
        # x, u is azimuth, y, v is cross-track
        shp = self.shp

        # for the time being take sigma_0 as 1
        nrcs=np.ones(shp)

        # generate a set of rotation points (in this case the centers of the flow)
        sz_x = shp[0] * self.x_res
        sz_y = shp[1] * self.y_res  # assuming the 20/40 meter resolution of the EW mode and 5/20 in IW mode
        x_c = np.arange(self.floe_dist/2, sz_x-self.floe_dist / 2, self.floe_dist)  # x_c [m]
        y_c = np.ones(len(x_c)) * self.floe_dist / 2
        ny = len(np.arange(self.floe_dist/2, sz_y-self.floe_dist / 2, self.floe_dist))
        x_c_temp=x_c # from here we make a couple of cross-track copies
        for i in range(1,ny):
            x_c = np.append(x_c,x_c_temp)
            y_c = np.append(y_c,np.ones(len(x_c_temp)) * self.floe_dist * (i+0.5))

        # add some random positions
        x_c=x_c+np.random.rand(len(x_c))*(self.floe_dist-self.floe_dia)
        y_c = y_c + np.random.rand(len(x_c)) * (self.floe_dist - self.floe_dia)

        # find pixels near the center of rotation
        x_cp = np.floor(x_c / self.x_res)  # x_cp [pixels] (we pretend the center is always in the middle of the pixel)
        y_cp = np.floor(y_c / self.y_res)
        dx = round(self.floe_dia / 2 / self.x_res)  # distance from center in along-track direction [pixels]
        dy = round(self.floe_dia / 2 / self.y_res)

        # compute velocities
        v_c = np.arange(-dx, dx, 1) * self.x_res * np.deg2rad(self.theta)
        u_c = -np.arange(-dy, dy, 1) * self.y_res * np.deg2rad(self.theta)
        m_v = np.ones((len(u_c), 1))
        m_u = np.ones((len(v_c), 1))
        v_c = np.transpose(m_v * v_c)
        u_c = m_u * u_c

        # velocities caused by rotation
        u_t=np.zeros(shp)
        v_t=np.zeros(shp)
        L = np.zeros(shp) # give a zero drift value outside of the ice floes (happens actually 15 lines further)
        for i in range(0, len(x_cp)):
            x_arr = np.arange(x_cp[i] - dx, x_cp[i] + dx, 1)
            x_arr = x_arr.astype(int)
            y_arr = np.arange(y_cp[i] - dy, y_cp[i] + dy, 1)
            y_arr = y_arr.astype(int)

            for j in range(0,len(x_arr)): # next line gives a bit spherical shape
                for k in range(0+int(np.absolute(len(x_arr)/2-j)**2/(self.x_res/self.y_res)**2),
                               len(y_arr)-int(np.absolute(len(x_arr)/2-j)**2/(self.x_res/self.y_res)**2)):
                    u_t[x_arr[j]][y_arr[k]] = u_t[x_arr[j]][y_arr[k]]+u_c[j][k]
                    v_t[x_arr[j]][y_arr[k]] = v_t[x_arr[j]][y_arr[k]]+v_c[j][k]
                    L[x_arr[j]][y_arr[k]]=1

        # drift velocities (assumption that fdir is the angle with respect to azimuth flight direction)
        u_t = u_t + np.multiply(np.multiply(self.fspd,np.cos(np.deg2rad(self.fdir))),L)
        v_t = v_t + np.multiply(np.multiply(self.fspd,np.sin(np.deg2rad(self.fdir))),L)

        return u_t, v_t

    # generate data based on Tandem-X output (Scheiber et al., 2011)
    def t2(self,datadir,fname,x0): # x0 determines the part of scene
        # you can vary x0 between 0 and 422.9 km, because the scene is 522.9 km long (if you want a square scene)

        # provides a scaled version of the magnitude
        vel = readsim.read_from_mat(datadir, fname)
        vel = vel['y']/255*0.5/2.6 # maximum value is 255 (white), which represents 0.5 meter displacement in 2.6 seconds

        # cut the scene (makes it 100 km x 100 km)
        # these vector matrices are quite large (1000x1000), so it is better if we regrid
        vel=vel[x0*10:(x0+100)*10,:] # we can make it more flexible if we want

        # regridding
        x_orig=np.linspace(0, 100, 1000, endpoint=False) # 1000 points over 100 km long grid
        y_orig = np.linspace(0, 100, 1000, endpoint=False)
        f = interp2d(y_orig, x_orig, vel, kind='cubic') # keep it consistent x-dir is along-track
        x_int=np.arange(0, self.shp[0]*self.x_res/1000, self.x_res/1000) # grid size can still be changed here
        y_int = np.arange(0, self.shp[1] * self.x_res/1000, self.x_res/1000)  # grid size can still be changed here
        vel_int=f(y_int,x_int)

        # compute velocity vectors
        u=np.multiply(vel_int, np.cos(np.deg2rad(self.fdir)))
        v=np.multiply(vel_int,np.sin(np.deg2rad(self.fdir)))

        return u,v # output vectors are shape

    # get velocity data from model output
    def t3(self,datadir,fname,x_0,y_0): # input x_0 and y_0 are the bottom-left corner coordinates

        # as we do not known the precise coordinates of the model, we just assume the satellite is flying North-South

        # upper limits
        x_e=x_0+self.shp[0]*self.x_res
        y_e=y_0+self.shp[1]*self.y_res

        # read model (u is here South-North velocity, v West-East)
        u_m,v_m,x_m,y_m=readsim.read_from_npz(datadir, fname) # the y-coordinate is East-West, the x-coordinate South-North
        x_m=max(x_m)-x_m # reverse sign of x_m

        # get data within boundaries
        u_m=u_m[np.logical_and(x_m>=x_0, x_m<=x_e)]
        v_m=v_m[np.logical_and(x_m>=x_0, x_m<=x_e)]
        y_m=y_m[np.logical_and(x_m>=x_0, x_m<=x_e)]
        x_m = x_m[np.logical_and(x_m >= x_0, x_m <= x_e)]

        u_m = u_m[np.logical_and(y_m >= y_0, y_m <= y_e)]
        v_m = v_m[np.logical_and(y_m >= y_0, y_m <= y_e)]
        x_m = x_m[np.logical_and(y_m >= y_0, y_m <= y_e)]
        y_m = y_m[np.logical_and(y_m >= y_0, y_m <= y_e)]


        # set (0,0) as origin
        x_m=x_m-np.min(x_m); y_m=y_m-np.min(y_m)

        # resample to grid locations
        x,y=np.mgrid[0:self.shp[0],0:self.shp[1]]
        x=x*self.x_res
        y=y*self.y_res
        p=np.zeros((len(x_m),2)); p[:,0]=x_m; p[:,1]=y_m
        u=griddata(p,u_m,(x,y),method='linear')
        v = griddata(p, v_m, (x, y), method='linear')

        return u,v

    # calls forward model to compute dca, phase and nrcs (from t1, synthetic input)
    def l1(self, obs_geo,pol):
        # get velocity field
        u, v = self.t1()

        # set polarization (1=hh,2=vv,3=hv,4=vh)
        if pol == 'hh': x=0
        if pol == 'vv': x=1
        if pol == 'hv': x=2
        if pol == 'vh': x=3

        # get nrcs amplitude (at the moment one per scene)
        amp_nrcs_mono=self.fwdm.fwd_nrcs_monostatic(self.shp,obs_geo.inc_m)
        amp_nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)
        amp_nrcs_mono_db=drtls.db(amp_nrcs_mono)
        amp_nrcs_bist_db = drtls.db(amp_nrcs_bist)

        # compute nrcs field based on two-layer fields
        print(amp_nrcs_mono_db)
        print(amp_nrcs_bist_db)
        nrcs = np.ones((self.shp[0],self.shp[1],3))
        nrcs[:,:,0] = nrcs[:,:,0]*amp_nrcs_bist_db[x] # Harmony in front of Sentinel-1
        nrcs[:, :, 1] = nrcs[:, :, 1] * amp_nrcs_mono_db[x] # Sentinel-1
        nrcs[:, :, 2] = nrcs[:, :, 2] * amp_nrcs_bist_db[x] # Harmony behind Sentinel-1

        # forward model (input velocity field, incidence angles and bistatic angle)
        dca, phase = self.fwdm.fwd_ph_dca(u, v,
                            obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # return observed quantities + noise
        return nrcs, dca, phase, u, v

    # calls forward model to compute dca, phase and nrcs (from t3, modelled drift input)
    def l2(self, obs_geo,pol,datadir,fname,x_0):

        # get velocity field
        u, v = self.t2(datadir,fname, x_0)  # at the moment we just grab a piece out of the Tandem-X scene

        # set polarization (1=hh,2=vv,3=hv,4=vh)
        if pol == 'hh': x=0
        if pol == 'vv': x=1
        if pol == 'hv': x=2
        if pol == 'vh': x=3

        # get nrcs amplitude (at the moment one per scene)
        amp_nrcs_mono=self.fwdm.fwd_nrcs_monostatic(self.shp,obs_geo.inc_m)
        amp_nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)
        amp_nrcs_mono_db=drtls.db(amp_nrcs_mono)
        amp_nrcs_bist_db = drtls.db(amp_nrcs_bist)

        # compute nrcs field based on two-layer fields
        print(amp_nrcs_mono_db)
        print(amp_nrcs_bist_db)
        nrcs = np.ones((self.shp[0],self.shp[1],3))
        nrcs[:,:,0] = nrcs[:,:,0]*amp_nrcs_bist_db[x] # Harmony in front of Sentinel-1
        nrcs[:, :, 1] = nrcs[:, :, 1] * amp_nrcs_mono_db[x] # Sentinel-1
        nrcs[:, :, 2] = nrcs[:, :, 2] * amp_nrcs_bist_db[x] # Harmony behind Sentinel-1

        # forward model (input velocity field, incidence angles and bistatic angle)
        dca, phase = self.fwdm.fwd_ph_dca(u, v,
                            obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # return observed quantities + noise
        return nrcs, dca, phase, u, v

    # calls forward model to compute dca, phase and nrcs (from t3, modelled drift input)
    def l3(self, obs_geo,pol,datadir,fname,x_0,y_0):

        # get velocity field
        u, v = self.t3(datadir, fname, x_0, y_0)

        # set polarization (1=hh,2=vv,3=hv,4=vh)
        if pol == 'hh': x=0
        if pol == 'vv': x=1
        if pol == 'hv': x=2
        if pol == 'vh': x=3
        if pol == 'hh+hv': x = 4


        # get nrcs power (at the moment one per scene)
        nrcs_mono=self.fwdm.fwd_nrcs_monostatic(self.shp,obs_geo.inc_m)
        nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)
        nrcs_mono_db=drtls.db(nrcs_mono)
        nrcs_bist_db = drtls.db(nrcs_bist)

        # compute nrcs field based on two-layer fields
        print(nrcs_mono_db)
        print(nrcs_bist_db)
        print(drtls.db(nrcs_bist[0]+nrcs_bist[2]))
        nrcs = np.ones((self.shp[0],self.shp[1],3))
        if x < 4:
            nrcs[:,:,0] = nrcs[:,:,0]*nrcs_bist_db[x] # Harmony in front of Sentinel-1
            nrcs[:, :, 1] = nrcs[:, :, 1] * nrcs_mono_db[x] # Sentinel-1
            nrcs[:, :, 2] = nrcs[:, :, 2] * nrcs_bist_db[x] # Harmony behind Sentinel-1
        if x == 4:
            nrcs[:, :, 0] = nrcs[:, :, 0] * drtls.db(nrcs_bist[0]+nrcs_bist[2])  # Harmony in front of Sentinel-1
            nrcs[:, :, 1] = nrcs[:, :, 1] * nrcs_mono_db[0]   # Sentinel-1
            nrcs[:, :, 2] = nrcs[:, :, 2] * drtls.db(nrcs_bist[0]+nrcs_bist[2])   # Harmony behind Sentinel-1

        # forward model (input velocity field, incidence angles and bistatic angle)
        dca, phase = self.fwdm.fwd_ph_dca(u, v,
                            obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # return observed quantities + noise
        return nrcs, dca, phase, u, v

