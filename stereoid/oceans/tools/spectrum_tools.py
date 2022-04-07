import logging
from collections import namedtuple
from typing import Tuple, Optional

import numpy
import numpy.typing as npt
import stereoid.oceans.waves.wave_spectra as swave_spectra
import stereoid.oceans.waves.spectral_conversions as spectral_conv
import stereoid.oceans.waves.high_resolution_var as hr_var
import stereoid.utils.tools as tools
from stereoid.oceans.forward_models import SAR_spectra as SAR_model
from stereoid.oceans import ObsGeoAngles
from stereoid.oceans.forward_models.wrappers import (
    interp_weights as griddata_step1,
    interpolate as griddata_step2,
)

# Define logger level for debug purposes
logger = logging.getLogger( __name__ )
ObsGeoTrio = namedtuple( "ObsGeoTrio", [ "concordia", "discordia", "sentinel1" ] )


def wave_number_grids( lambda_min, lambda_max, n_k ):
    """Wavelengths and wave number on grids"""
    g = 9.81
    k_min = 2 * numpy.pi / lambda_max  # minimum wave number
    k_max = 2 * numpy.pi / lambda_min  # should at least pass the Bragg wave
    # number
    # k_x = k_min * np.arange(1, n_k + 1)
    # vector of wave numbers (single side)
    k_x = numpy.reshape(
        10 ** numpy.linspace( numpy.log10( k_min ), numpy.log10( k_max ), n_k ), (1, n_k)
    )
    # extend domain (distance increase higher wave noms)
    # k_x[ 20: ] = k_x[ 20: ] * 1.015 ** np.arange(2, n_k - 20)
    # double sided spectrum
    k_x = numpy.append( numpy.append( -numpy.flip( k_x ), 0 ), k_x )
    dk = numpy.gradient( k_x, 1 )
    # two-dimensionnal
    k_x = numpy.dot( numpy.ones( (n_k * 2 + 1, 1) ), k_x.reshape( 1, n_k * 2 + 1 ) )
    k_y = numpy.transpose( k_x )
    k = numpy.sqrt( k_x ** 2 + k_y ** 2 )
    omega = numpy.where( k > 0, numpy.sqrt( g * k ), 0 )
    # 0 is cross-track direction waves, 90 along-trac
    phi = numpy.arctan2( k_y, k_x )
    # patch size matrix, Compute the outer product of two vectors.
    dks = numpy.outer( dk, dk )
    return { "k_x": k_x, "k_y": k_y, "k": k, "omega": omega, "phi": phi, "dks": dks }


def wave_number_grids_sar( scene_size, dx = 5, dy = 20 ):
    # wave numbers for SAR spectra
    # wave numbers in a Cartesian grids (kx=cross,ky=along)
    g = 9.81
    Nx = int( scene_size / dx )
    Ny = int( scene_size / dy )
    kx = numpy.ones( (1, Nx) )
    ky = numpy.ones( (Ny, 1) )
    dk = 2 * numpy.pi / scene_size  # fundamental frequency
    kx[ 0, 0:int( Nx / 2 ) ] = dk * numpy.arange( 0, Nx / 2 )
    kx[ 0, int( Nx / 2 ): ] = dk * numpy.arange( -Nx / 2, 0 )
    kx = numpy.dot( numpy.ones( (Ny, 1) ), kx )
    ky[ 0:int( Ny / 2 ), 0 ] = dk * numpy.arange( 0, Ny / 2 )
    ky[ int( Ny / 2 ):, 0 ] = dk * numpy.arange( -Ny / 2, 0 )
    ky = numpy.dot( ky, numpy.ones( (1, Nx) ) )
    k = numpy.sqrt( kx ** 2 + ky ** 2 )
    omega = numpy.sqrt( g * k )  # angular velocity
    phi = numpy.arctan2( ky, kx )  # 0 is cross-track direction waves, 90 along-track
    shp = k.shape

    # 0 is cross-track direction waves, 90 along-track
    dks = dk * dk * numpy.ones( kx.shape )
    return kx, ky, k, omega, phi, dks


def make_SAR_spectra(
        ws,
        model: dict,
        lambda_max: float,
        mod_transfer: dict,
        wn: dict,
        obs_geo_trio: ObsGeoTrio,
        spec_samp: int,
        n: int,
        swell: Optional[ bool ] = False,
        neq_spec: Optional[ str ] = "SWAN",
        progress_bar: Optional[ bool ] = True,
) -> tuple[ npt.ArrayLike ]:
    # override (maybe not necessary, check this)
    # obs_geo.set_swath(
    # incm, np.arange(tsc.shape[1]).reshape((1, tsc.shape[1])) * grid_spacing
    # )
    model_shp = model[ "sst" ].shape
    mshp = (int(numpy.floor(model_shp[0] / spec_samp)), int(numpy.floor(model_shp[1] / spec_samp)))
    # compute one SAR spectrum per [spec_samp] km x [spec_samp] km
    kx, ky, k, omega, phi, dks = wave_number_grids_sar( lambda_max )
    kshp = k.shape
    pg = progress_bar
    ws_dir = 90 - (ws.dir - 180)

    # co-spectra
    polbase = [ 'm', 'M' ]
    co_spec = { "S1": { }, "HA": { }, "HB": { } }
    cr_spec = { "S1": { }, "HA": { }, "HB": { } }
    macs = { "S1": { }, "HA": { }, "HB": { } }
    cutoff = { "S1": { }, "HA": { }, "HB": { } }
    shp = kx.shape
    SHPshp = (mshp[ 0 ], mshp[ 1 ], shp[ 0 ], shp[ 1 ])
    for key in co_spec.keys():
        if key == "S1":
            # Here for now I chose to use H/V for S1, but we could also just stay with I (=H) and O (=V)
            co_spec[ key ] = { "H": numpy.zeros( SHPshp ), "V": numpy.zeros( SHPshp ) }
            cr_spec[ key ] = { "H": numpy.zeros( SHPshp, dtype = 'complex' ), "V": numpy.zeros( SHPshp, dtype = 'complex' ) }
            macs[ key ] = { "H": numpy.zeros( mshp, dtype = 'complex' ), "V": numpy.zeros( mshp, dtype = 'complex' ) }
            cutoff[ key ] = { "H": numpy.zeros( mshp ), "V": numpy.zeros( mshp ) }
        else:
            co_spec[ key ] = { polbase[ 0 ]: numpy.zeros( SHPshp ), polbase[ 1 ]: numpy.zeros( SHPshp ) }
            cr_spec[ key ] = { polbase[ 0 ]: numpy.zeros( SHPshp, dtype = 'complex' ), polbase[ 1 ]: numpy.zeros( SHPshp, dtype = 'complex' ) }
            macs[ key ] = { polbase[ 0 ]: numpy.zeros( mshp, dtype = 'complex' ), polbase[ 1 ]: numpy.zeros( mshp, dtype = 'complex'  ) }
            cutoff[ key ] = { polbase[ 0 ]: numpy.zeros( mshp ), polbase[ 1 ]: numpy.zeros( mshp ) }

    # look in two directions through the scene
    for j in tools.progress( 0, model_shp[ 1 ], step = spec_samp, progress_bar = pg ):

        # observations geometry
        (
            obs_geo_c_angles_j,
            obs_geo_d_angles_j,
        ) = obs_geo_trio.concordia.get_angles_at_index(
            [ 0, j ]
        ), obs_geo_trio.discordia.get_angles_at_index(
            [ 0, j ]
        )
        inc_tx = obs_geo_c_angles_j.inc_m
        inc_rxc = obs_geo_c_angles_j.inc_b
        inc_rxd = obs_geo_d_angles_j.inc_b
        bist_c = obs_geo_c_angles_j.bist_ang
        bist_d = obs_geo_d_angles_j.bist_ang
        S1_angles = ObsGeoAngles( inc_tx, inc_tx, 0 )
        HA_angles = ObsGeoAngles( inc_tx, inc_rxc, bist_c )
        HB_angles = ObsGeoAngles( inc_tx, inc_rxd, bist_d )
        #print(numpy.rad2deg(HA_angles.inc_m),numpy.rad2deg(HA_angles.inc_b),numpy.rad2deg(HA_angles.bist_ang))

        # rotations for cutoff computations (heading satellite)
        alpha_rot = numpy.arctan2( numpy.sin( HA_angles.bist_ang ) * numpy.sin( HA_angles.inc_b ),
                                numpy.sin( HA_angles.inc_m ) + numpy.cos( HA_angles.bist_ang ) * numpy.sin( HA_angles.inc_b ) )
        kx_h = kx * numpy.cos( alpha_rot ) + ky * numpy.sin( alpha_rot )
        ky_h = ky * numpy.cos( alpha_rot ) - kx * numpy.sin( alpha_rot )
        xy = numpy.column_stack( (kx.flatten(), ky.flatten()) )
        uv = numpy.column_stack( (kx_h.flatten(), ky_h.flatten()) )
        vtx_h, wts_h = griddata_step1( xy, uv )

        # rotations for cutoff computations (trailing satellite)
        alpha_rot = numpy.arctan2( numpy.sin( HB_angles.bist_ang ) * numpy.sin( HB_angles.inc_b ),
                                numpy.sin( HB_angles.inc_m ) + numpy.cos( HB_angles.bist_ang ) * numpy.sin( HB_angles.inc_b ) )
        kx_t = kx * numpy.cos( alpha_rot ) + ky * numpy.sin( alpha_rot )
        ky_t = ky * numpy.cos( alpha_rot ) - kx * numpy.sin( alpha_rot )
        xy = numpy.column_stack( (kx.flatten(), ky.flatten()) )
        uv = numpy.column_stack( (kx_t.flatten(), ky_t.flatten()) )
        vtx_t, wts_t = griddata_step1( xy, uv )

        # make a reference equilibrium spectrum, which will be modulated later
        if neq_spec != 'SWAN':
            nwnd_mean = numpy.mean( model[ "wnd_norm" ] )
            dwnd_mean = numpy.mean( wn[ "phi_w" ] )
            Bm, B_neq, B_eq, I_swpc = Kudry(
                wn[ "k_x" ], wn[ "k_y" ], nwnd_mean, 0, dwnd_mean, wn[ "dks" ] )

        for i in range( 0, model_shp[ 0 ], spec_samp ):

            E = ws.efth[ 0, j + i * mshp[ 1 ], :, : ]
            E = numpy.array( E.values )
            S_lw = spectral_conv.SWAN2Cartesian(
                E, ws.freq.values, ws_dir.values, wn[ "k_x" ], wn[ "k_y" ], wn[ "dks" ]
            )
            B_lw = wn[ "k" ] ** 4 * S_lw
            # Local wind
            nwnd_local = model[ "wnd_norm" ][ i, j ]
            if swell is True:
                logger.info( "Warning swell currently not added to wave " "spectrum!" )

            # short-wave spectrum
            if neq_spec == "SWAN":
                Kudry = swave_spectra.Kudry_spec
                Bm, B_neq, B_eq, I_swpc = Kudry(
                    wn[ "k_x" ], wn[ "k_y" ], nwnd_local, 0, wn[ "phi_w" ], wn[ "dks" ], S = S_lw
                )
                Nm = numpy.where( wn[ "k" ] > 0, wn[ "omega" ] / wn[ "k" ] * Bm, 0 )
                dN = (
                        mod_transfer[ "ux" ] * model[ "dudx" ][ i, j ]
                        + mod_transfer[ "vx" ] * model[ "dvdx" ][ i, j ]
                        + mod_transfer[ "uy" ] * model[ "dudy" ][ i, j ]
                        + mod_transfer[ "vy" ] * model[ "dvdy" ][ i, j ]
                )
                # wave action after current
                N = Nm + dN
                # curvature after current
                B_sw = N / wn[ "omega" ] * wn[ "k" ]
            if neq_spec != "SWAN":
                if j == 0 and i == 0:
                    logger.info(
                        "Non_equilibrium from Elfouhaily \n"
                        "Non-local wind used for Kudryavtsev spectrum "
                        "\n"
                        "Transfer functions to alter short-waves by "
                        "currents and local wind \n"
                    )

                # alterations from the current
                dN = (
                        mod_transfer[ "ux" ] * model[ "dudx" ][ i, j ]
                        + mod_transfer[ "vx" ] * model[ "dvdx" ][ i, j ]
                        + mod_transfer[ "uy" ] * model[ "dudy" ][ i, j ]
                        + mod_transfer[ "vy" ] * model[ "dvdy" ][ i, j ]
                )
                # alternations from the wind
                dB = mod_transfer[ "wnd" ] * model[ "wnd_anomaly" ][ i, j ] / nwnd_mean * Bm
                N = Nm + dN  # wave action after current
                # curvature after current + wind
                B_sw = N / wn[ "omega" ] * wn[ "k" ] + dB

            # merge wave spectra
            I_kp = numpy.argmax( S_lw )
            k_p = numpy.sqrt(
                wn[ "k_x" ].ravel()[ I_kp ] ** 2 + wn[ "k_y" ].ravel()[ I_kp ] ** 2
            )
            B = swave_spectra.merge_spectra( B_lw, B_sw, wn[ "k_x" ], wn[ "k_y" ], 10 * k_p )
            S_ku = numpy.where( B > 0, wn[ "k" ] ** -4 * B, 0 )

            ## on this grid the SAR spectrum is computed
            # get long-wave spectrum
            E = ws.efth[ 0, j + i * mshp[ 1 ], :, : ]
            E = numpy.array( E.values )
            S = spectral_conv.SWAN2Cartesian(
                E, ws.freq.values, ws_dir.values, kx, ky, dks
            )
            S[ 0, 0 ] = 0

            if swell == 1:
                logger.info( "Warning swell not added to wave spectrum!" )

            # scaling to work with Fourier transforms
            # S = S * dks * dks * numberofk * numberofk
            S = S * dks * kshp[ 0 ] * kshp[ 1 ]  # dks is already the two-dimensional cell size


            ii = int( i / spec_samp )
            jj = int( j / spec_samp )

            #import time
            #t=time.time()
            # we need the short-wave Kudryavtsev spectrum (S_ku) and its wave numbers (kx_ku,ky_ku)
            cospec_temp, crspec_temp = SAR_model.run_spectra_SWB( obs_geo_trio, inc_tx, S, kx, ky, S_ku, wn[ "k_x" ], wn[ "k_y" ],
                                                     nwnd_local, wn[ "phi_w" ], n, cross = 1, noise = 1, ord = 4 )

            # co-spectra
            co_spec[ 'S1' ][ 'V' ][ ii, jj, :, : ] = cospec_temp[ 'S1' ][ 'V' ][ :, : ]
            co_spec[ 'S1' ][ 'H' ][ ii, jj, :, : ] = cospec_temp[ 'S1' ][ 'H' ][ :, : ]
            co_spec[ 'HA' ][ 'm' ][ ii, jj, :, : ] = cospec_temp[ 'HA' ][ 'm' ][ :, : ]
            co_spec[ 'HA' ][ 'M' ][ ii, jj, :, : ] = cospec_temp[ 'HA' ][ 'M' ][ :, : ]
            co_spec[ 'HB' ][ 'm' ][ ii, jj, :, : ] = cospec_temp[ 'HB' ][ 'm' ][ :, : ]
            co_spec[ 'HB' ][ 'M' ][ ii, jj, :, : ] = cospec_temp[ 'HB' ][ 'M' ][ :, : ]

            # cr-spectra
            cr_spec[ 'S1' ][ 'V' ][ ii, jj, :, : ] = crspec_temp[ 'S1' ][ 'V' ][ :, : ]
            cr_spec[ 'S1' ][ 'H' ][ ii, jj, :, : ] = crspec_temp[ 'S1' ][ 'H' ][ :, : ]
            cr_spec[ 'HA' ][ 'm' ][ ii, jj, :, : ] = crspec_temp[ 'HA' ][ 'm' ][ :, : ]
            cr_spec[ 'HA' ][ 'M' ][ ii, jj, :, : ] = crspec_temp[ 'HA' ][ 'M' ][ :, : ]
            cr_spec[ 'HB' ][ 'm' ][ ii, jj, :, : ] = crspec_temp[ 'HB' ][ 'm' ][ :, : ]
            cr_spec[ 'HB' ][ 'M' ][ ii, jj, :, : ] = crspec_temp[ 'HB' ][ 'M' ][ :, : ]

            #from matplotlib import pyplot as plt
            #plt.figure(figsize=(10,5))
            #plt.subplot(1,2,1)
            #plt.imshow(numpy.fft.fftshift(numpy.real(cr_spec[ 'HB' ][ 'm' ][ ii, jj, :, : ])))
            #plt.colorbar(orientation='horizontal')
            #plt.subplot( 1, 2, 2 )
            #plt.imshow(numpy.fft.fftshift(numpy.imag(cr_spec[ 'HB' ][ 'm' ][ ii, jj, :, : ])),vmin=-50,vmax=50)
            #plt.colorbar(orientation='horizontal')
            #plt.show()

            #print(time.time()-t)
            #t = time.time()
            # cut-off and macs
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'S1' ][ 'V' ][ :, : ], kx, ky, S1_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1 )
            cutoff[ 'S1' ][ 'V' ][ ii, jj ] = cutoff_temp
            macs[ 'S1' ][ 'V' ][ ii, jj ] = macs_temp
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'HA' ][ 'm' ][ :, : ], kx, ky, HA_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1, vtx = vtx_h, wts = wts_h )
            cutoff[ 'HA' ][ 'm' ][ ii, jj ] = cutoff_temp
            macs[ 'HA' ][ 'm' ][ ii, jj ] = macs_temp
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'HB' ][ 'm' ][ :, : ], kx, ky, HB_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1, vtx = vtx_t, wts = wts_t )
            cutoff[ 'HB' ][ 'm' ][ ii, jj ] = cutoff_temp
            macs[ 'HB' ][ 'm' ][ ii, jj ] = macs_temp
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'S1' ][ 'H' ][ :, : ], kx, ky, S1_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1 )
            cutoff[ 'S1' ][ 'H' ][ ii, jj ] = cutoff_temp
            macs[ 'S1' ][ 'H' ][ ii, jj ] = macs_temp
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'HA' ][ 'M' ][ :, : ], kx, ky, HA_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1, vtx = vtx_h, wts = wts_h )
            cutoff[ 'HA' ][ 'M' ][ ii, jj ] = cutoff_temp
            macs[ 'HA' ][ 'M' ][ ii, jj ] = macs_temp
            cutoff_temp, macs_temp = SAR_model.cutoff_and_macs( crspec_temp[ 'HB' ][ 'M' ][ :, : ], kx, ky, HB_angles,
                                                      compute_macs = 1,
                                                      compute_cutoff = 1, vtx = vtx_t, wts = wts_t )
            cutoff[ 'HB' ][ 'M' ][ ii, jj ] = cutoff_temp
            macs[ 'HB' ][ 'M' ][ ii, jj ] = macs_temp
            #print( time.time() - t )

    return co_spec, cr_spec, macs, cutoff


def spectrum_short_waves_swan(
        model: dict,
        lambda_min: float,
        lambda_max: float,
        n_k: int,
        fetch: Optional[ float ] = 100e3,
):
    """Get reference spectrum from SWAN or other implemented model"""
    # neq_spec = 'SWAN'

    # mean wind direction
    # scene size cannot be too big
    wave_number = wave_number_grids( lambda_min, lambda_max, n_k )
    phi_w = (numpy.mean( numpy.arctan2( model[ "wnd_v" ], model[ "wnd_u" ] ) ))

    wave_number[ "phi_w" ] = phi_w
    # (short-wave) spectrum from Kudry1999, Kudry2003, Kudry2005 based on
    # appendices from Yuroyskaya2013, KCM2014
    # we use one reference spectrum here for short waves, maybe it is better
    # to directly put the long waves into Kudry_spec to get right equilibrium
    U_mean = numpy.nanmean( model[ "wnd_norm" ] )
    Bm, B_neq, B_eq, I_swpc = swave_spectra.Kudry_spec(
        wave_number[ "k_x" ], wave_number[ "k_y" ], U_mean, fetch, phi_w, wave_number[ "dks" ]
    )
    Sm = numpy.where( wave_number[ "k" ] > 0, Bm * wave_number[ "k" ] ** -4, 0 )
    # Nm = numpy.where(wave_number['k'] > 0,
    #                  wave_number['omega'] / wave_number['k'] * Bm, 0)

    # significant wave height
    # Hs = 4 * numpy.sqrt(numpy.sum(Sm * wave_number['dks']))

    # - Compute spatial transfer function for short-wave variations
    # These current modulation transfer functions should be applied to the
    # action spectrum 'Nm'
    Tux, Tvx, Tuy, Tvy = hr_var.Rascle2017_currents(
        Sm, wave_number[ "k_x" ], wave_number[ "k_y" ], U_mean, fetch, m_star = 0.9
    )

    # This wind modulation transfer function should be applied to the
    # curvature spectrum 'Bm'
    Tw = hr_var.Johannessen2005_wind(
        wave_number[ "k_x" ], wave_number[ "k_y" ], U_mean, numpy.degrees( phi_w ), m_star = 0.9
    )
    mod_transfer = { "ux": Tux, "vx": Tvx, "uy": Tuy, "vy": Tvy, "wnd": Tw }
    return mod_transfer, wave_number
