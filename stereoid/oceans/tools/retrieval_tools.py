import os
import numpy
import xarray as xr

from stereoid.oceans import ObsGeo, FwdModel, RadarModel, RetrievalModel,FwdModelRIM
import stereoid.oceans.tools.observation_tools as obs_tools
import stereoid.oceans.tools.read_tools as read_tools
import stereoid.sar_performance as strsarperf
from drama.utils.filtering import smooth1d



def smooth2d(data, s):
    return smooth1d(smooth1d(data, s, axis=0), s, axis=1)


def read_lut(list_lut: dict):
    ''' Read Lookup tables '''

    along_track_separation_km = 450
    dic_lut = {}
    #for key, lut_file in list_lut.items():
    #    dic_lut[key] = read_tools.(lut_file, )
    for key in list_lut.keys():
        list_lut[key]['xarray'] = xr.open_dataset(list_lut[key]['file'])
    #nrcsdata = xr.open_dataset(list_lut['nrcs']['file'])
    #dopdata = xr.open_dataset(os.path.join(rimdir,rimdop[along_track_separation_km]))
    #imacsdata = xr.open_dataset(os.path.join(rimdir,imacs[along_track_separation_km]))
    #cutoffdata = xr.open_dataset(os.path.join(rimdir,cutoff[along_track_separation_km]))
    return list_lut


def read_L1(ifile: str, var: str) -> numpy.ndarray:
    ## Read L1 data
    if  os.path.splitext(ifile)[1] == '.nc':
        dic = read_tools.read_netcdf(ifile, var)
    else:
        dic = read_tools.read_pickle(ifile)
    print(dic[var]['S1'].keys())
    shp = numpy.shape(dic[var]['S1']['V'][:])
    array = numpy.zeros((shp[0], shp[1], 3, 2))
    i = 0
    for sat in dic[var].keys():
        j = 0
        for pol in dic[var][sat].keys():
            array[:, :, i, j] = dic[var][sat][pol][:]
            j +=1
        i += 1
    lon = dic['longitude']
    lat = dic['latitude']
    return array, lon, lat


def fwd_model_rim(list_lut: dict, obs_geo, dx):
    nrcs = list_lut['nrcs']['xarray']
    dop = list_lut['dop']['xarray']
    imacs = list_lut['imacs']['xarray']
    cut_off = list_lut['cut_off']['xarray']

    fwdm = FwdModelRIM(nrcs, dop, imacs, cut_off, None, dspd=2,
                       duvec=0.25, model="RIM")

    ## Instantiate retrieval model
    retm = RetrievalModel(fwdm, obs_geo.concordia, obs_geo.discordia,
                          grid_spacing=dx, cartesian=True)

    return fwdm, retm


## Wind stress retrieval
def retrieve_wind(dic_l1, retm, pol='V'):
    if pol == 'V':
        pol_ind = 1
    else:
        pol_ind = 0
    nrcs = dic_l1['nrcs'][:, :, :, 1]
    imacs = dic_l1['imacs'][:, :, :, 1]

    #w_u, w_v, dca_fwd = retm.retrieval_1(nrcs, imacs, dir0=0,
    #                                     sigma_nrcs_db=0.2, window="hamming",
    #                                     pol_ind=1)
    _res = retm.retrieval_1(nrcs, imacs, dir0=-90, sigma_nrcs_db=0.2,
                            sigma_imacs=0.02e-3, sigma_dir0=50,
                            window="hamming", pol_ind=1)
    w_u, w_v, j1a, j1b, j1d0, dca_fwd = _res
    #wdir = np.arctan2(fwdm.w_v.reshape((fwdm.w_v.size, 1)),
    #                  fwdm.w_u.reshape((1, fwdm.w_u.size,)))
    return w_u, w_v, dca_fwd

    ## TSC retrieval
def retrieve_tsc(dic_l1, retm, dca_fwd):
    # obsgeo.bist_ang.shape
    # mskout = np.sum(wind, axis=-1) < 39
    # dca_fwd = dca_fwd * mskout[:,:, np.newaxis]
    dca_fwd[dca_fwd == 0] = numpy.nan
    dca = dic_l1['dop'][:, :, :, 1]
    tscv, a, b025 = retm.tscv(dca, dca_fwd, s1_weight=0.25)
    return tscv[:, :, 0], tscv[:, :, 1]


'''    
    # tscv[np.abs(tscv) > 4] = np.nan
    # tscv_w05, a, b05 = retm.tscv(r_dca, dca_fwd, s1_weight=0.5)
    # usv, a, bu = retm.tscv(r_dca[:,:,:,1], 0 * dca_fwd, s1_weight=0.25)
    # sigma_dca = radarm.sigma_dop(r_nrcs)
    # # sigma_dca[...,0] = np.sqrt(4)
    # # sigma_dca[...,1:2] = 1
    # # Geophysical covariance
    # cov_geo = sgm.geonoise_cohmatrix(obsgeo) * (fwdm.sigma_dca)**2
    # tscv_w, a, bw = retm.tscv(r_dca[:,:,:,1], dca_fwd, weighted=True, sigma_dca=sigma_dca, cov_geo=cov_geo)
    # tscv_w[np.abs(tscv_w) > 4] = np.nan
    # # tscv_noradar, a, b = retm.tscv(s_dca, dca_fwd)
    # tscv[np.isnan(tscv)] = 0
    # tscv_w05[np.isnan(tscv_w05)] = 0

    # usv[np.isnan(usv)] = 0


    # 2km filtered tsc
    tscf = smooth2d(tscv, 2)
    tscwf =  smooth2d(tscv_w, 2)
    tscvv = tscv.copy()
    tscvv[np.isinf(tscv)] = 0
    usvv = usv.copy()
    usvv[np.isinf(usv)] = 0
    # print(tscv_w[300,200:203])
    # print(tscv[300,200:203])
    # sigma_dca[300,200:203]
    # tscwfnn = np.where(np.isnan(tscwf), tscf, tscwf)
    ax = 1
    print(np.std(tscwf[10:600,10:200,ax]))# - tscf)
    print(np.std(tscf[10:600,10:200,ax]))
    print(np.std((tscwf - tsc)[10:600,10:200,ax]))
    print(np.std((tscf - tsc)[10:600,10:200,ax]))
    print(bw[300,200])
    print(b025[0,200])
    print(b05[0,200])


    # tscv_w[np.isnan(tscv_w)] = 0
'''

def compute_vorticity(tsc, usvv, tscvv, tscv_noradar):
    ## Vorticity
    # Original
    dvtsc_dy, dvtsc_dx = np.gradient(tsc[:, :, 1], dy, dx)
    dutsc_dy, dutsc_dx = np.gradient(tsc[:, :, 0], dy, dx)
    vort_tsc = dvtsc_dx - dutsc_dy
    div_tsc = dutsc_dx + dvtsc_dy

    dvusv_dy, dvusv_dx = np.gradient(usvv[:, :, 1], dy, dx)
    duusv_dy, duusv_dx = np.gradient(usvv[:, :, 0], dy, dx)
    vort_usv = dvusv_dx - duusv_dy
    div_usv = duusv_dx + dvusv_dy

    # Simulated
    dvtscf_dy, dvtscf_dx = np.gradient(tscvv[:, :, 1], dy, dx)
    dutscf_dy, dutscf_dx = np.gradient(tscvv[:, :, 0], dy, dx)
    vort_tscf = dvtscf_dx - dutscf_dy
    div_tscf = dutscf_dx + dvtscf_dy


    # Without Doppler errors
    dvtscf_noradar_dy, dvtscf_noradar_dx = np.gradient(tscv_noradar[:, :, 1], dy, dx)
    dutscf_noradar_dy, dutscf_noradar_dx = np.gradient(tscv_noradar[:, :, 0], dy, dx)
    vort_tscf_noradar = dvtscf_noradar_dx - dutscf_noradar_dy
    div_tscf_noradar = dutscf_noradar_dx + dvtscf_noradar_dy


def compute_filtered_gradient(grid_spacing, tscvv, tscwf, tsc, usvv):
    from drama.utils.filtering import GradientFilter
    vormin = -1e-4
    vormax = 1e-4
    gf = GradientFilter(grid_spacing, grid_spacing, 5e3, 5e3, edge_data=True, type='gaussian')
    gfu = GradientFilter(grid_spacing, grid_spacing, 5e3, 5e3, edge_data=True, type='gaussian')
    dutscfdx, dutscfdy = gfu.gradient(tscvv[..., 0])
    dvtscfdx, dvtscfdy = gf.gradient(tscvv[..., 1])
    dutscwfdx, dutscwfdy = gfu.gradient(tscwf[..., 0])
    dvtscwfdx, dvtscwfdy = gf.gradient(tscwf[..., 1])
    dutscdx, dutscdy = gfu.gradient(tsc[..., 0])
    dvtscdx, dvtscdy = gf.gradient(tsc[..., 1])
    duusvdx, duusvdy = gfu.gradient(usvv[..., 0])
    dvusvdx, dvusvdy = gf.gradient(usvv[..., 1])

    gvort_tscf = dvtscfdx - dutscfdy
    gdiv_tscf = dutscfdx + dvtscfdy
    gvort_tscwf = dvtscwfdx - dutscwfdy
    gdiv_tscwf = dutscwfdx + dvtscwfdy
    gvort_tsc = dvtscdx - dutscdy
    gdiv_tsc = dutscdx + dvtscdy
    gvort_usv = dvusvdx - duusvdy
    gdiv_usv = duusvdx + dvusvdy



