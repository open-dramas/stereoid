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
from matplotlib import path
from pygeodesy.sphericalNvector import LatLon
from scipy import ndimage

class SceneGenerator(object):
    def __init__(self, fwdm, shp, x_res, y_res, floe_dia=1500, floe_dist=1800, theta=0.1, fspd=2.0, fdir=45):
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

    # get velocity data from model output (just chops a piece out)
    def t3(self,datadir,fname,x_0,y_0): # input x_0 and y_0 are the bottom-left corner coordinates

        # as we do not known the precise coordinates of the model, we just assume the satellite is flying North-South

        # upper limits
        x_e=x_0+self.shp[0]*self.x_res
        y_e=y_0+self.shp[1]*self.y_res


        # read model (u is here South-North velocity, v West-East)
        u_m,v_m,x_m,y_m=readsim.read_from_npz(datadir, fname) # the y-coordinate is East-West, the x-coordinate South-North
        x_m=max(x_m)-x_m # reverse sign of x_m

        # get data within boundaries
        u_m=u_m[x_m>=x_0]
        v_m=v_m[x_m>=x_0]
        y_m=y_m[x_m>=x_0]
        x_m = x_m[x_m >= x_0]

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

    # get velocity data from model output (gets the actual location)
    # it give the North-East velocity components
    def t3b(self, datadir, fname, lon_swath, lat_swath):
        # I think it is best to call this one directly and later do interpolations per 30 km swath
        # to avoid any memory issues
        # use bistatic swath to compute the longitude and latitudes of the swath
        # you need the time of the over pass and the date the get the filename
        # note that in constrast to other passes to output velocities are with respect the model orientation

        # read data
        n = readsim.read_neXtSIM_npz(datadir, fname)

        # make a polygon to read the data of interest
        shp = lon_swath.shape
        lat_n = lat_swath[:, 0]; lat_f = lat_swath[:, shp[1] - 1]
        lon_n = lon_swath[:, 0]; lon_f = lon_swath[:, shp[1] - 1]
        lon_n = lon_n[lat_n > 68]; lat_n = lat_n[lat_n > 68] # the neXtSIM model only has data above 65 latitude
        lon_f = lon_f[lat_f > 68]; lat_f = lat_f[lat_f > 68]
        lon_fi = lon_f[::-1]; lat_fi=lat_f[::-1] # invert

        # two polygons to avoid dateline issues
        lon_p1 = np.concatenate((lon_n[np.absolute(lon_n) < 90], lon_fi[np.absolute(lon_fi) < 90]));
        lat_p1 = np.concatenate((lat_n[np.absolute(lon_n) < 90], lat_fi[np.absolute(lon_fi) < 90]));
        if len(lon_p1) > 0:
            lon_p1 = np.append(lon_p1, lon_p1[0]);lat_p1 = np.append(lat_p1, lat_p1[0])
        if len(lon_p1) == 0:
            lon_p1=np.zeros(5); lat_p1=np.zeros(5)
        lon_p2 = np.concatenate((lon_n[np.absolute(lon_n) > 90], lon_fi[np.absolute(lon_fi) > 90]));
        lat_p2 = np.concatenate((lat_n[np.absolute(lon_n) > 90], lat_fi[np.absolute(lon_fi) > 90]));
        if len(lon_p2) > 0:
            lon_p2 = np.append(lon_p2, lon_p2[0]);lat_p2 = np.append(lat_p2, lat_p2[0])
            lon_p2[lon_p2 < 0] = lon_p2[lon_p2 < 0] + 360
        if len(lon_p2) == 0:
            lon_p2=np.zeros(5); lat_p2=np.zeros(5)

        # find interesting data
        lon_m=n['lon']
        lat_m=n['lat']
        #lon_temp = n['lon'][n['i']]; lon_m = lon_temp.mean(axis=1)
        #lat_temp = n['lat'][n['i']]; lat_m = lat_temp.mean(axis=1)
        p1 = path.Path(np.column_stack((lon_p1, lat_p1)))
        p2 = path.Path(np.column_stack((lon_p2, lat_p2)))
        in_poly1 = p1.contains_points(np.column_stack((lon_m, lat_m)))
        lon_m360 = np.zeros(len(lon_m));lon_m360[:] = lon_m[:];lon_m360[lon_m360 < 0] = lon_m360[lon_m360 < 0] + 360
        in_poly2 = p2.contains_points(np.column_stack((lon_m360, lat_m)))

        # get velocities (these are with respect the model orientation)
        u=n['u']
        v=n['v']
        #u_temp = n['u'][n['i']]; u = u_temp.mean(axis=1)
        #v_temp = n['v'][n['i']]; v = v_temp.mean(axis=1)

        # they are either in one or the other polygon
        I = np.logical_or(in_poly1, in_poly2)

        # convert velocities to north and east (we still have to check if we should account for a latitude dependency)
        v_e=u[I]*np.cos(np.deg2rad(lon_m[I]+45))+v[I]*np.sin(np.deg2rad(lon_m[I]+45))
        v_n = -u[I] * np.sin(np.deg2rad(lon_m[I] + 45)) + v[I] * np.cos(np.deg2rad(lon_m[I] + 45))

        return lon_m[I],lat_m[I],v_e,v_n # returns velocities in the swath

    # to avoid memory issues we do the interpolation here per 30 km or so
    # this is more-or-less the length of the swath
    # North-East velocity components should be provided, but it outputs the along-/across-track components
    def t3b_interp(self, lon, lat, lon_m, lat_m, u_m, v_m):
        # because of some heritage issues, we work with u_m and v_m as the East and North velocities, respectively.

        # if we pass 90 degrees longitude we unwrap to avoid dateline issues
        if np.absolute(np.mean(lon)) > 90:
            lon[lon < 0]=lon[lon < 0]+360
            lon_m[lon_m < 0] = lon_m[lon_m < 0] + 360

        # reduce size for interpolation
        min_lon=min(np.ravel(lon))
        max_lon=max(np.ravel(lon))
        min_lat=min(np.ravel(lat))
        max_lat=max(np.ravel(lat))
        u_m=u_m[lon_m < max_lon];v_m=v_m[lon_m < max_lon]
        lat_m=lat_m[lon_m< max_lon];lon_m=lon_m[lon_m < max_lon]
        u_m = u_m[lon_m > min_lon];v_m = v_m[lon_m > min_lon]
        lat_m = lat_m[lon_m > min_lon];lon_m = lon_m[lon_m > min_lon]
        u_m = u_m[lat_m < max_lat];v_m = v_m[lat_m < max_lat]
        lon_m = lon_m[lat_m < max_lat];lat_m = lat_m[lat_m < max_lat]
        u_m = u_m[lat_m > min_lat];v_m = v_m[lat_m > min_lat]
        lon_m = lon_m[lat_m > min_lat];lat_m = lat_m[lat_m > min_lat]

        u=1; v=1
        shp=u_m.shape
        if shp[0] > 10:
            # interpolate u and v (are with respect the model orientation)
            #fu=interp2d(lon_m,lat_m,u_m,'cubic')
            #fv=interp2d(lon_m,lat_m,v_m,'cubic')
            #u=fu(np.ravel(lon),np.ravel(lat))
            #v=fv(np.ravel(lon),np.ravel(lat))

            #shp=lon.shape
            #u=np.reshape(u,shp)
            #v=np.reshape(v,shp)

            # these are interpolated East (u) and North (v) velocities
            u = griddata((lat_m, lon_m), u_m, (lat, lon), method='nearest')
            v = griddata((lat_m, lon_m), v_m, (lat, lon), method='nearest')

        ## convert to along-/across-track velocities
        # this bearing computation doesn't like certain values, but is appears to be happy on -180 - 180 deg
        if np.absolute(np.mean(lon)) > 90:
            lon[lon > 180] = lon[lon > 180] - 360

        # bearing (we just use a single bearing at the center of the grid, I don't think it will vary much)
        # over 20 km along-track, we see variations of 3 degrees maximum, so 1.5 degrees maximum difference
        shp_m=lon.shape
        y_m=int(shp_m[0]/2);x_m=int(shp_m[1]/2)
        p1=LatLon(lat[y_m,x_m],lon[y_m][x_m])
        p2=LatLon(lat[y_m+1,x_m],lon[y_m+1][x_m])
        b=p1.initialBearingTo(p2)
        b_r=np.deg2rad(b)

        # along-track is u_a, cross-track is v_c
        u_a = np.sin(b_r)*u+np.cos(b_r)*v
        v_c = np.cos(b_r)*u-np.sin(b_r)*v

        return u_a, v_c, shp

    '''
    # generate synthetic height data
    def t4(self,rh,rw,ro):
        # rh is ridge height (max height)
        # rw is ridge width (half-width, we use a Gaussian to estimate the shape)
        # ro is ridge orientation (degrees with respect to top of image)

        # x is azimuth, y is cross-track
        shp = self.shp


        # pixels
        x=np.arange(0,shp[0])*self.x_res
        y=np.arange(0,shp[1])*self.y_res

        # generate height data
        h=np.zeros(shp)

        # y0 and x0
        y0=np.mean(y)
        x0=np.mean(x)

        # for each pixel we compute the radius from (y0,x0)
        # then for each pixel we compute the distance with respect to the ridge
        for i in range(0,shp[1]):
            for j in range(0,shp[0]):
                r=np.sqrt((y[i]-y0)**2+(x[j]-x0)**2)
                phi=np.arctan2(x[j]-x0,y[i]-y0)-np.deg2rad(ro)
                d=r*np.cos(phi)

                # compute height at grid location
                # technically we have to integrate the height over the grid cell,
                # but we assume this is a good enough approximation
                h[j][i]=rh*np.exp(-d**2/rw**2)

        return h
    '''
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

    # calls forward model to compute dca, phase and nrcs (from t2, modelled drift input)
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
        print(u.shape)
        # set polarization (1=hh,2=vv,3=hv,4=vh)
        if pol == 'hh': x=0
        if pol == 'vv': x=1
        if pol == 'hv': x=2
        if pol == 'vh': x=3
        if pol == 'hh+hv': x = 4


        # get nrcs power (at the moment one per scene)
        nrcs_mono=self.fwdm.fwd_nrcs_monostatic(self.shp,obs_geo.inc_m)
        nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)
        #print(drtls.db(nrcs_bist[0]+nrcs_bist[2]))

        # grid the nrcs
        nrcs = np.ones((self.shp[0],self.shp[1],3))
        if x < 4:
            nrcs[:, :, 0] = nrcs[:,:,0] * drtls.db(nrcs_bist[x]) # Harmony in front of Sentinel-1
            nrcs[:, :, 1] = nrcs[:, :, 1] * drtls.db(nrcs_mono[x]) # Sentinel-1
            nrcs[:, :, 2] = nrcs[:, :, 2] * drtls.db(nrcs_bist[x]) # Harmony behind Sentinel-1
        if x == 4:
            nrcs[:, :, 0] = nrcs[:, :, 0] * drtls.db(nrcs_bist[0]+nrcs_bist[2])  # Harmony in front of Sentinel-1
            nrcs[:, :, 1] = nrcs[:, :, 1] * drtls.db(nrcs_mono[0])   # Sentinel-1
            nrcs[:, :, 2] = nrcs[:, :, 2] * drtls.db(nrcs_bist[0]+nrcs_bist[2])   # Harmony behind Sentinel-1

        # forward model (input velocity field, incidence angles and bistatic angle)
        dca, phase = self.fwdm.fwd_ph_dca(u, v,
                            obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # return observed quantities + noise
        return nrcs, dca, phase, u, v

        # calls forward model to compute dca, phase and nrcs (from t3, modelled drift input)
    def l3b(self, obs_geo, pol, lon_m,lat_m,v_e,v_n,lon_g,lat_g):

        # get velocity field
        u, v, shp = self.t3b_interp(lon_g,lat_g,lon_m,lat_m,v_e,v_n) # enter East and North velocities and get back interpolated along and across
        nrcs = 1; dca = 1; phase = 1; # do something in case we do not find any data
        u = ndimage.median_filter( u, 7 ); # this is for cleaning the edges from the interpolation
        v = ndimage.median_filter( v, 7 ); # only checked for 2 km x 2 km

        # in case we have data, we will do some computations
        if shp[0] != 0:

            # set polarization (1=hh,2=vv,3=hv,4=vh)
            if pol == 'hh': x = 0
            if pol == 'vv': x = 1
            if pol == 'hv': x = 2
            if pol == 'vh': x = 3
            if pol == 'hh+hv': x = 4

            # get nrcs power (at the moment one per scene)
            #nrcs_mono = self.fwdm.fwd_nrcs_monostatic(self.shp, obs_geo.inc_m)
            nrcs_mono = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_m, 0)
            nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

            # grid the nrcs
            nrcs = np.ones((self.shp[0], self.shp[1], 3))
            if x < 4:
                nrcs[:, :, 0] = nrcs[:, :, 0] * drtls.db(nrcs_bist[x])  # Harmony in front of Sentinel-1
                nrcs[:, :, 1] = nrcs[:, :, 1] * drtls.db(nrcs_mono[x])  # Sentinel-1
                nrcs[:, :, 2] = nrcs[:, :, 2] * drtls.db(nrcs_bist[x])  # Harmony behind Sentinel-1
            if x == 4:
                nrcs[:, :, 0] = nrcs[:, :, 0] * drtls.db(nrcs_bist[0] + nrcs_bist[2])  # Harmony in front of Sentinel-1
                nrcs[:, :, 1] = nrcs[:, :, 1] * drtls.db(nrcs_mono[0])  # Sentinel-1
                nrcs[:, :, 2] = nrcs[:, :, 2] * drtls.db(nrcs_bist[0] + nrcs_bist[2])  # Harmony behind Sentinel-1

            # forward model (input velocity field, incidence angles and bistatic angle)
            dca, phase = self.fwdm.fwd_ph_dca(u, v, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # return observed quantities + noise
        return nrcs, dca, phase, u, v, shp

    # calls forward model to compute nrcs and phase for height (from t4, synthetic input)
    # note that height differences also cause changes in the ground-range location, but we do not take this into account
    '''
    def l4(self, obs_geo,pol,rh,rw,ro,b_cross):

        # get velocity field
        h = self.t4(rh,rw,ro) # ridge height, width and direction (with respect to North)

        # set polarization (1=hh,2=vv,3=hv,4=vh)
        if pol == 'hh': x=0
        if pol == 'vv': x=1
        if pol == 'hv': x=2
        if pol == 'vh': x=3
        if pol == 'hh+hv': x = 4

        # get nrcs power
        # this assume a flat surface with small-scale roughness, which is probably not the best for ridges
        #nrcs_mono=self.fwdm.fwd_nrcs_monostatic(self.shp,obs_geo.inc_m)
        nrcs_bist = self.fwdm.fwd_nrcs_bistatic(self.shp, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang)

        # grid the nrcs
        nrcs = np.ones((self.shp[0],self.shp[1]))
        if x < 4:
            nrcs = nrcs * drtls.db(nrcs_bist[x]) # Harmony in front of Sentinel-1

        if x == 4:
            nrcs = nrcs * drtls.db(nrcs_bist[0]+nrcs_bist[2])  # Harmony in front of Sentinel-1

        # forward model
        phase,phase_flat=self.fwdm.fwd_ph_xti(h, obs_geo.inc_m, obs_geo.inc_b, obs_geo.bist_ang, b_cross)

        # return observed quantities + noise
        return nrcs, phase, phase_flat, h
    '''