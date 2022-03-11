import os
import logging
from collections import namedtuple
from typing import Optional, Union, Tuple, TypeVar, Type

import numpy as np
import numpy.typing as npt
import scipy.interpolate as interp

import drama.utils as drtls
import drama.geo as geo
from drama.performance.sar import NESZdata
from drama.geo.derived_geo import BistaticRadarGeometry
from stereoid.oceans import ATIPerf, DCAPerf

__author__ = "Paco Lopez Dekker"
__email__ = "F.LopezDekker@tudeft.nl"

# Define logger level for debug purposes
logger = logging.getLogger(__name__)
T = TypeVar("T")
ObsGeoAngles = namedtuple('ObsGeoAngles', ['inc_m', 'inc_b', 'bist_ang'])


class ObsGeo(object):
    def __init__(self, inc_m: float, inc_b: float, bist_ang: float,
                 swth_geo: Optional[Union[geo.SingleSwathBistatic, BistaticRadarGeometry]] = None,
                 ascending: Optional[bool] = True,
                 h_orb: Optional[float] = 693e3):
        '''
        ObsGeo holds variables that relate to the observation geometry of a bistatic radar.

        It is typically initialised using a SingleSwath instance or a
        BistaticRadarGeometry instance. Altering the incidence angle of the
        observation geometry triggers recalculation and update of the bistatic
        angle and the incidence angle of the secondary radar.
        Parameters
        ----------
        inc_m: float
            Incident angle of the main satellite.
        inc_b: float
            Incident angle of the secondary satellite.
        bist_ang: float
            Bistatic angle between the two satellites.
        swth_geo: geo.SingleSwathBistatic or BistaticRadarGeometry (and subclasses)
            Object that describes the geometry of the swath (Default is None).
        ascending: boolean
            Whether the pass is ascending or descending (Default is True).
        h_orb: float
             Orbit height (Default value is 693e3 m)
        '''
        self.swth_geo = swth_geo
        self.ascending = ascending
        self.inc_b = inc_b
        self.bist_ang = bist_ang
        self._inc_m = inc_m
        self.h_orb = h_orb

    def get_angles_at_index(self, key):
        angles = (self.inc_b, self.bist_ang, self.inc_m)
        indexed_angles = []
        for angle in angles:
            try:
                indexed_angles.append(angle[tuple(key)])
            except TypeError:   # object is not subscriptable
                pass            # index only properties that are arrays
        return ObsGeoAngles(*indexed_angles)

    @classmethod
    def from_swath_geo(cls, inc_m: float, swath_geo,
                       ascending: Optional[bool] = True):
        inc_m_r = np.radians(inc_m)
        inc_b = np.degrees(swath_geo.inc2slave_inc(inc_m_r,
                                                   ascending=ascending))
        bist_ang = np.degrees(swath_geo.inc2bistatic_angle_az(inc_m_r,
                                                        ascending=ascending))
        return cls(inc_m, inc_b, bist_ang, swath_geo, ascending)

    @classmethod
    def from_companion_polarizations(
        cls: Type[T],
        inc_m: Union[float, npt.ArrayLike],
        companion_pol: BistaticRadarGeometry,
        ascending: bool = True,
    ) -> T:
        inc_m_r = np.radians(inc_m)
        inc_b = np.degrees(companion_pol.inc2slave_inc(inc_m_r, ascending=ascending))
        bist_ang = np.degrees(companion_pol.inc2bistatic_angle_az(inc_m_r, ascending))
        return cls(inc_m, inc_b, bist_ang, companion_pol, ascending)

    @property
    def inc_m(self) -> float:
        return self._inc_m

    @inc_m.setter
    def inc_m(self, inc_m: float):
        self._inc_m = inc_m
        if self.swth_geo is not None:
            inc_m_r = np.radians(inc_m)
            geo = self.swth_geo.inc2slave_inc
            self.inc_b = np.degrees(geo(inc_m_r, ascending=self.ascending))
            geo = self.swth_geo.inc2bistatic_angle_az
            self.bist_ang = np.degrees(geo(inc_m_r, ascending=self.ascending))

    def set_swath(self, inc_near: float, gr_v: np.ndarray):
        """ Sets geometry for a set of gr_ponts w.r.t. to a incident angle

        Parameters
        ----------
        inc_near: float
            incident angle at begin of swath
        gr_v: np.array
            matrix of ground ranges, with zero at inc_near
        """
        qgeo = geo.QuickRadarGeometry(self.h_orb, degrees=True)
        gr0 = qgeo.inc_to_gr(inc_near)
        gr = gr_v + gr0
        inc = qgeo.gr_to_inc(gr)
        dinc = inc_near - qgeo.gr_to_inc(gr0)  # To fix numerical errors
        self.inc_m = inc + dinc


class RadarModel(object):
    def __init__(self, obs_geo: ObsGeo, sentinel_fls: Optional[dict] = None,
                 dual_fls: Optional[dict] = None,
                 ati_fls: Optional[dict] = None,
                 sentinel_nesz: Optional[NESZdata] = None,
                 dual_nesz: Optional[NESZdata] = None,
                 ati_nesz: Optional[NESZdata] = None,
                 az_res: Optional[float] = 20, grg_res: Optional[float] = 5,
                 b_ati: Optional[float] = 4.5, prod_res: Optional[float] = 2e3,
                 dual_name: Optional[str] = 'tud_2020_dual6m',
                 ati_name: Optional[str] = 'tud_2020_half'):
        """Implements STEREOID/Harmomy multistatic radar model.

        Parameters
        ----------
        obs_geo : ObsGeo
            Obseration geometry.
        sentinel_fls : dict or None, optional
            Dictionary of files with calculated Sentinel-1 performances.
        dual_fls : dict or None, optional
            Dictionary of files with calculated companion full antenna
            performances.
        ati_fls : dict or None, optional
            Dictionary of files with calculated companion ATI (single phase
            center) performances.
        sentinel_nesz : NESZdata or None, optional
            Supersedes NESZ in sentinel_fls
        dual_nesz : NESZdata or None, optional.
            Supersedes NESZ in dual_fls.
        ati_nesz : NESZdata or None, optional
            Supersedes NESZ in ati_fls.
        az_res : float
            Azimuth resolution, defaults to 20 m (IWS)
        grg_res : float
            Ground range resolution, defaults to 5 m.
        b_ati : float
            Along-track short baseline, defaults to 4.5 m.
        prod_res : float
            Product resolution, defaults to 2e3 m.
        dual_name : name of dual antenna configuration in case dual_nesz is
        given
        ati_name : name of single antenna configuration in case ati_nesz is
        given

        Returns
        -------
        type
            Description of returned object.

        """
        self.obs_geo = obs_geo
        self.b_ati = b_ati
        # if provided, read NESZs from corresponding files
        if type(sentinel_fls) == dict:
            self.s1_nesz = NESZdata.from_file(sentinel_fls["nesz"])
            self.txname = sentinel_fls["txname"]
        else:
            self.txname = 'sentinel'

        if type(dual_fls) == dict:
            self.dual_nesz = NESZdata.from_file(dual_fls["nesz"])
            self.rx_dual_name = dual_fls["rxname"]
        else:
            self.rx_dual_name = dual_name

        if type(ati_fls) == dict:
            self.ati_nesz = NESZdata.from_file(ati_fls["nesz"])
            self.rx_ati_name = ati_fls["rxname"]
        else:
            self.rx_ati_name = ati_name
        # TODO read ambiguities, etc.

        # if provided use provided NESZ data
        if type(sentinel_nesz) == NESZdata:
            self.s1_nesz = sentinel_nesz

        if type(dual_nesz) == NESZdata:
            self.dual_nesz = dual_nesz

        if type(ati_nesz) == NESZdata:
            self.ati_nesz = ati_nesz
        self.inc2s1_nesz = interp.interp1d(self.s1_nesz.inc_v,
                                           self.s1_nesz.nesz)
        self.inc2dual_nesz = interp.interp1d(self.dual_nesz.inc_v,
                                             self.dual_nesz.nesz)
        self.inc2ati_nesz = interp.interp1d(self.ati_nesz.inc_v,
                                            self.ati_nesz.nesz)
        self.ati_perf = None
        self.dca_perf = None
        self.s1_dca_perf = None
        self.az_res = az_res
        self.grg_res = grg_res
        # This calls some code...
        self.prod_res = prod_res

    @property
    def prod_res(self):
        return self.__prod_res

    @prod_res.setter
    def prod_res(self, prod_res):
        self.__prod_res = prod_res
        self.ati_perf = ATIPerf(self.ati_nesz, self.b_ati, prod_res,
                                az_res=self.az_res, grg_res=self.grg_res)
        self.dca_perf = DCAPerf(self.dual_nesz, self.b_ati, prod_res,
                                az_res=self.az_res, grg_res=self.grg_res,
                                tx_name=self.txname, rx_name=self.rx_dual_name)
        self.s1_dca_perf = DCAPerf(self.s1_nesz, self.b_ati, prod_res,
                                   az_res=self.az_res, grg_res=self.grg_res,
                                   tx_name=self.txname, rx_name=self.txname)

    def add_errors(self, nrcs_v: dict, dca_v: dict, isv_im_v: dict,
                   noise: Optional[bool] = True, best: Optional[bool] = True
                   ) -> Tuple[dict, dict, dict]:
        """Add instrument errors to input data."""
        listkey = list(nrcs_v.keys())
        nshp = nrcs_v[listkey[0]].shape
        # dca_f = dca_v.reshape((int(dca_v.size / shp[-1]), shp[-1]))
        # nrcs_f = nrcs_v.reshape((int(dca_v.size / shp[-1]), shp[-1]))
        dca_o = {}
        isv_im_v = {}
        if noise:
            for key in listkey:
                if 'mono' in key:
                    s_dop = self.s1_dca_perf.sigma_dop(self.obs_geo.inc_m,
                                                       drtls.db(nrcs_v[key]))
                elif 'bi' in key:
                    s_dop1 = self.ati_perf.sigma_dop(self.obs_geo.inc_m,
                                                     drtls.db(nrcs_v[key]))
                    s_dop2 = self.dca_perf.sigma_dop(self.obs_geo.inc_m,
                                                     drtls.db(nrcs_v[key]))
                    if best:
                        s_dop = np.stack([s_dop1, s_dop2]).min(axis=0)
                    else:
                        s_dop = s_dop1
                else:
                    logger.info(f'{key} unkown to compute nrcs and Doppler '
                                'noise')
                dca_o[key] = dca_v[key] + s_dop * np.random.randn(*nshp)
            nrcs_o = {}
            for key in listkey:
                nrcs_o[key] = (nrcs_v[key] + np.random.randn(*nshp)
                               * self.sigma_nrcs_dict(nrcs_v[key]))
        else:
            nrcs_o = nrcs_v
        return nrcs_o, dca_o, isv_im_v

    def sigma_nrcs(self, nrcs_v: dict) -> dict:
        """Compute SNR driven NRCS uncertainty.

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
        listkey = list(nrcs_v.keys())
        shp = nrcs_v[listkey[0]].shape
        rshp = nrcs_v[listkey[0]].size
        cind = int(self.dual_nesz.nesz.shape[0]/2)
        n_looks = self.prod_res**2 / self.az_res / self.grg_res
        sigma_nrcs = {}
        for key in listkey:
            if 'mono' in key:
                nesz = 10**(self.inc2s1_nesz(self.obs_geo.inc_m)[cind] / 10)
            else:
                nesz = 10**(self.inc2dual_nesz(self.obs_geo.inc_m)[cind] / 10)
            if type(nesz) == np.ndarray:
                nrcs_ = nrcs_v[key]
                nesz_ = nesz
            else:
                nrcs_ = nrcs_v[key].reshape(rshp)
                nesz_ = np.array(nesz)
            snrs = nrcs_ / nesz_
            alpha_p = np.sqrt(1/n_looks * ((1+1 / snrs)**2 + 1 / snrs**2))
            sigma_nrcs[key] = (alpha_p * nrcs_).reshape(shp)
        return sigma_nrcs

    def sigma_dop(self, nrcs_v: dict) -> dict:
        """Compute SNR driven Doppler uncertaity.

        Parameters
        ----------
        nrcs_v : ndarray
            NRCS values, last dimension should have two or three elements,
            corresonding to the Sentinel-1 and one or two companions.

        Returns
        -------
        ndarray
            Doppler measurement uncertainties, with same dimensions as nrcs_v.

        """
        listkey = list(nrcs_v.keys())
        shp = nrcs_v[listkey[0]].shape
        rshp = nrcs_v[listkey[0]].size
        sigma_dca = {}
        for key in nrcs_v.keys():
            nrcs_f = nrcs_v[key].reshape(rshp)
            _ncrs = drtls.db(nrcs_f).reshape(shp)
            if 'mono' in key:
                sigma_dca[key] = self.s1_dca_perf.sigma_dop(self.obs_geo.inc_m,
                                                            _ncrs).flatten()

            else:
                sigma_dca[key] = self.ati_perf.sigma_dop(self.obs_geo.inc_m,
                                                         _ncrs).flatten()
            sigma_dca[key] = sigma_dca[key].reshape(shp)
        return sigma_dca


if __name__ == '__main__':
    from drama.io import cfg
    import stereoid.utils.config as st_config
    paths = st_config.parse(section="Paths")
    # %% Prepare....
    datadir = '/Users/plopezdekker/Documents/WORK/STEREOID/DATA/Ocean'
    fname = "C_band_nrcs_dop_ocean_simulation.nc"
    fnameisv = "C_band_isv_ocean_simulation.nc"
    main_dir = "/Users/plopezdekker/Documents/WORK/STEREOID"
    pardir = paths["par"]
    parfile = os.path.join(pardir, "Hrmny_2020_1.cfg")
    conf = cfg.ConfigFile(parfile)
    along_track_separation = 350e3
    swth_bst = geo.SingleSwathBistatic(par_file=parfile,
                                       dau=along_track_separation)
    incm = 35
    obsgeo = ObsGeo.from_swath_geo(incm, swth_bst, ascending=True)
    obsgeo.inc_m = np.array([34, 35, 36])
    obsgeo.set_swath(35, np.array([0, 10e3, 20e3]))
    obsgeo.bist_ang
    obsgeo.inc_m
    # %%
    inc_v = np.linspace(20, 50)
    la_v = geo.inc_to_look(np.radians(inc_v), 693e3)
    nesz = np.zeros_like(la_v).reshape((1, la_v.size)) - 26
    nesz = np.linspace(-23, -26, la_v.size).reshape((1, la_v.size))
    s1_nesz = NESZdata(la_v, inc_v, nesz, nesz, [0], conf, "IWS", 0)
    dual_nesz = NESZdata(la_v, inc_v, nesz + 3, nesz + 3, [0], conf, "IWS", 0)
    ati_nesz = NESZdata(la_v, inc_v, nesz + 6, nesz + 6, [0], conf, "IWS", 0)
    radar = RadarModel(obsgeo, sentinel_nesz=s1_nesz, dual_nesz=dual_nesz,
                       ati_nesz=ati_nesz, b_ati=6)
    nrcs = np.array([[0.1, 0.1, 0.1], [0.01, 0.01, 0.05], [0.01, 0.01, 0.05]])
    print(radar.sigma_dop(nrcs) * 0.054/2)
    print(radar.sigma_nrcs(nrcs))
    radar.add_errors(nrcs, np.zeros_like(nrcs), 0)
