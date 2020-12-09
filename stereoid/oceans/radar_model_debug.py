import os

import numpy as np

import drama.geo as geo
from drama.io import cfg
import stereoid.utils.config as st_config
from stereoid.oceans import retrieval_performance
from stereoid.oceans.radar_model import ObsGeo, RadarModel
from drama.performance.sar import NESZdata

if __name__ == '__main__':

    paths = st_config.parse(section="Paths")
    # %% Prepare....
    datadir = paths["data"] / "Ocean"
    fname = "C_band_nrcs_dop_ocean_simulation.nc"
    fnameisv = "C_band_isv_ocean_simulation.nc"
    main_dir = paths["main"]
    pardir = paths["par"]
    parfile = os.path.join(pardir, "Hrmny_2020_1.cfg")
    conf = cfg.ConfigFile(parfile)
    along_track_separation = 350e3
    swth_bst = geo.SingleSwathBistatic(par_file=parfile, dau=along_track_separation)
    incm = 35
    obsgeo = ObsGeo.from_swath_geo(incm, swth_bst, ascending=True)
    # obsgeo.inc_m = np.array([34, 35, 36]) #.reshape((1,3))
    # obsgeo.set_swath(35, np.array([0, 10e3, 20e3])) #.reshape((1,3)))
    # obsgeo.bist_ang
    # obsgeo.inc_m
    # %%

    inc_v = np.linspace(20, 50)
    la_v = geo.inc_to_look(np.radians(inc_v), 693e3)
    nesz = np.zeros_like(la_v).reshape((1, la_v.size)) - 26
    nesz = np.linspace(-23, -26, la_v.size).reshape((1, la_v.size))
    s1_nesz = NESZdata(la_v, inc_v, nesz, nesz, [0], conf, "IWS", 0)
    dual_nesz = NESZdata(la_v, inc_v, nesz + 3, nesz + 3, [0], conf, "IWS", 0)
    ati_nesz = NESZdata(la_v, inc_v, nesz + 6, nesz + 6, [0], conf, "IWS", 0)
    radar = RadarModel(obsgeo, sentinel_nesz=s1_nesz, dual_nesz=dual_nesz, ati_nesz=ati_nesz, b_ati=6)
    retr_perf = retrieval_performance.RetrievalPerformance(
        maindir=main_dir,
        run_id="2020_1",
        parfile=pardir / "Hrmny_2020_1.cfg",
        d_at=350e3,
        b_ati=9,
        inc_m=35,
        prod_res=2e3,
        mode="IWS",
        rx_ati_name="tud_2020_9m_half",
        rx_dual_name="tud_2020_dual9m",
        nesz_s1=nesz,
        nesz_full=nesz+3,
        nesz_ati=nesz+6,
    )
    nrcs = retr_perf.fwdm.nrcs_lut(0, cart=True)
    # print(radar.sigma_nrcs(np.transpose(nrcs, axes=(1, 2, 0)) ))
    sigma = radar.sigma_nrcs(np.transpose(nrcs, axes=(1, 2, 0)))
