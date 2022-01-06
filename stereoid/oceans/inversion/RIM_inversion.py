__author__ = "Marcel Kleinherenbrink"
__email__ = "M.Kleinherenbrink@tudelft.nl"

import numpy as np
from stereoid.oceans.waves.wave_spectra import tuning_param_wb
from stereoid.oceans.waves.wave_spectra import Kudry_spec
from stereoid.oceans.waves.wave_spectra import spec_peak
from stereoid.oceans.forward_models.RIM_constants import constants as co
import netCDF4
from scipy.interpolate import griddata


# inversion of the RIM
def RIM_inversion( obsfile, LUTdir, wdir_est, pol = 'V', atd = 300 ):
    """Invert wind speed and direction from backscatter

        Parameters
        ----------

        Returns
        -------

    """

    # Read LUTs
    f_sigma = LUTdir + '/Backscatter/LUT_multistatic_' + str( atd ) + '_' + pol + '.nc4'
    # f_dopp=LUTdir + '/WaveDoppler/LUT_multistatic_' + str(atd) + '_' + pol + '.nc4'
    LUT_sigma = netCDF4.Dataset( f_sigma )
    # nc_dopp = netCDF4.Dataset( f_dopp )

    # Read scenario data
    obs = netCDF4.Dataset( obsfile )

    # shape
    shp = (obs.dimensions[ 'Y' ].size, obs.dimensions[ 'X' ].size)
    SHP = LUT_sigma[ "S1_prin" ][ :, :, :, : ].shape

    # assume a fully developed wave spectrum
    # nrcs_LUT = np.zeros((SHP[0],SHP[1],SHP[2],3))
    # nrcs_LUT[:,:,:,0]=LUT_sigma[ "S1_prin" ][ :, :, :, SHP[3]-1 ]
    # nrcs_LUT[ :, :, :, 1 ] = LUT_sigma[ "HA_prin" ][ :, :, :, SHP[3]-1 ]
    # nrcs_LUT[ :, :, :, 2 ] = LUT_sigma[ "HB_prin" ][ :, :, :, SHP[3]-1 ]
    print( 'Preparing LUTS' )
    nrcs_LUT, U10, WDIR, INCM = prepare_LUTS( LUT_sigma[ "S1_prin" ][ :, :, :, SHP[ 3 ] - 1 ],
                                              LUT_sigma[ "HA_prin" ][ :, :, :, SHP[ 3 ] - 1 ],
                                              LUT_sigma[ "HB_prin" ][ :, :, :, SHP[ 3 ] - 1 ],
                                              LUT_sigma[ "wind_speed" ], LUT_sigma[ "wind_direction" ],
                                              LUT_sigma[ "incident_angle" ] )
    SHP=nrcs_LUT.shape

    # extract nrcs from obs
    nrcs = np.zeros( (shp[ 0 ], shp[ 1 ], 3) )
    nrcs[ :, :, 0 ] = obs[ "S1_prin_sigma" ][ :, : ]
    nrcs[ :, :, 1 ] = obs[ "HA_prin_sigma" ][ :, : ]
    nrcs[ :, :, 2 ] = obs[ "HB_prin_sigma" ][ :, : ]
    # FIXME: this is hardcoded, but should come from teh observations
    incm = np.linspace( 31, 46, shp[ 1 ] )

    # go through all pixels
    print( 'Wind inversion step 1' )
    u10 = np.zeros( shp )
    wdir = np.zeros( shp )
    for j in range( 0, shp[ 1 ] ):
        if np.mod( j, 50 ) == 0:
            print( j )

        # LUT nrcs for incident angle
        I = np.argmin( np.absolute( incm[j] - INCM ) )
        nrcs_temp = nrcs_LUT[ :, :, I, : ]

        for i in range( 0, shp[ 0 ] ):
            # LUT nrcs with wind dir est
            dphi = WDIR - wdir_est[ i, j ]
            I = np.logical_or( np.absolute( dphi ) < 30, np.absolute( dphi ) > 330 )
            nrcs_temp2 = nrcs_temp[ :, I, : ]
            wdir_temp = WDIR[ I ]

            J = np.unravel_index( np.argmin( np.sum( (nrcs_temp2 - nrcs[ i, j, : ]) ** 2, 2 ) ),
                                  (SHP[ 0 ], nrcs_temp2.shape[ 1 ]) )

            '''
            from matplotlib import pyplot as plt
            print(nrcs_temp.shape)
            plt.figure(figsize=(15,6))
            plt.subplot(1,3,1)
            plt.plot(nrcs_temp[J[0],:,0])
            plt.plot( J[1],nrcs[i,j,0],'*')
            plt.subplot( 1, 3, 2 )
            plt.plot( nrcs_temp[ J[0], :,1] )
            plt.plot( J[1], nrcs[ i, j, 1 ],'*' )
            plt.subplot( 1, 3, 3 )
            plt.plot( nrcs_temp[ J[0], :,2] )
            plt.plot( J[1], nrcs[ i, j, 2 ],'*' )
            plt.show()
            '''

            # get wind speed
            u10[ i, j ] = U10[ J[ 0 ] ]
            wdir[ i, j ] = wdir_temp[ J[ 1 ] ]

    # close the netCDF's
    LUT_sigma.close()
    # nc_dopp.close()
    obs.close()

    return u10, wdir


def prepare_LUTS( S1_data, HA_data, HB_data, u10, wdir, incm, nws = 21, nwd = 37, ninc = 32 ):
    """Interpolates LUTS

            Parameters
            ----------

            Returns
            -------

    """
    # proper shape for griddata
    xi, yi, zi = np.meshgrid( wdir, u10, incm )
    xi = xi.ravel()
    yi = yi.ravel()
    zi = zi.ravel()

    # for interpolation
    U10 = np.linspace( np.min( u10 ), np.max( u10 ), nws, endpoint = True )
    WDIR = np.linspace( 0, 360, nwd, endpoint = True )
    INCM = np.linspace( np.min( incm ), np.max( incm ), ninc, endpoint = True )
    X, Y, Z = np.meshgrid( WDIR, U10, INCM )
    SHP = Z.shape
    X = X.ravel()
    Y = Y.ravel()
    Z = Z.ravel()

    # Full LUT
    nrcs_LUT = np.zeros( (SHP[ 0 ], SHP[ 1 ], SHP[ 2 ], 3) )
    nrcs_LUT[ :, :, :, 0 ] = griddata( (xi, yi, zi), S1_data.ravel(), (X, Y, Z), method = 'linear' ).reshape( SHP )
    nrcs_LUT[ :, :, :, 1 ] = griddata( (xi, yi, zi), HA_data.ravel(), (X, Y, Z), method = 'linear' ).reshape( SHP )
    nrcs_LUT[ :, :, :, 2 ] = griddata( (xi, yi, zi), HB_data.ravel(), (X, Y, Z), method = 'linear' ).reshape( SHP )

    '''
    print(nrcs_LUT.shape)
    print(SHP)
    print(INCM.shape)

    from matplotlib import pyplot as plt
    plt.figure( figsize = (15, 6) )
    plt.subplot( 1, 3, 1 )
    plt.plot( nrcs_LUT[ 5, :, 10, 0 ] )
    plt.subplot( 1, 3, 2 )
    plt.plot( nrcs_LUT[ 5, :, 10, 1 ] )
    plt.subplot( 1, 3, 3 )
    plt.plot( nrcs_LUT[ 5, :, 10, 2 ] )
    plt.show()
    '''

    return nrcs_LUT, U10, WDIR, INCM


if __name__ == "__main__":
    wdir_est = np.ones( (500, 240) ) * 270

    LUTdir = "/home/marcelmarina/Data/Harmony/RESULTS/LUT/"
    obsfile = "/home/marcelmarina/Data/Harmony/RESULTS/Scenarios/California/AllObs/Cal_R11_S01_300_10.nc4"
    u10, wdir = RIM_inversion( obsfile, LUTdir, wdir_est, pol = 'V', atd = 300 )

    from matplotlib import pyplot as plt

    plt.figure( figsize = (15, 10) )
    plt.subplot( 1, 2, 1 )
    plt.imshow( u10 * np.cos( np.deg2rad( wdir ) ), origin = 'lower', vmin = -15, vmax = 15, cmap = 'plasma' )
    plt.xlabel( 'u [m/s]' )
    plt.colorbar()
    plt.subplot( 1, 2, 2 )
    plt.imshow( u10 * np.sin( np.deg2rad( wdir ) ), origin = 'lower', vmin = -15, vmax = 15, cmap = 'plasma' )
    plt.xlabel( 'v [m/s]' )
    plt.colorbar()
    plt.show()
