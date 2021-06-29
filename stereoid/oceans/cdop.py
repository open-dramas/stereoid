__author__ = "Marcel Kleinherenbrink"
__email__ = "m.kleinherenbrink@tudelft.nl"

import warnings
import numpy as np
import scipy.interpolate
from matplotlib import pyplot as plt

# Ignore overflow errors for wind calculations over land
warnings.simplefilter("ignore", RuntimeWarning)

def model_parameters_Mouche(pol):
    # the omegas are from the Mouche et al. (2012) paper, but this paper appears to be missing lambdas and gammas
    # it cannot be used for the moment

    if pol == 'VV':
        omega = np.zeros((11, 4))
        omega[:, 0] = [14.5077150927, -11.4312028555, 1.28692747109, -1.19498666071, 1.778908726,
                       11.8880215573, 1.70176062351, 24.7941267067, -8.18756617111, 1.32555779345, -9.06560116738]
        omega[:, 1] = [1.27887019276, 16.4242081101, 0.325018607578, 0.969975702316, -0.016265075646,
                       -13.4031862615, -6.04613303002, 23.2186869807, 6.13874672206, -4.42736737765, 8.94943709074]
        omega[:, 2] = [22.2237414308, -3.63395681095, 0.403986575614, 4.47461213024, -6.91334859293,
                       -1.64290475596, -1.30503436654, 15.993470129, 0.801977535733, -0.5009830671, 1.31351068862]
        omega[:, 3] = [19.7873046673, 2.910815875, 1.03269004609, 3.17100261168, -3.80611082432,
                       4.098544669, 13, 0.484338480824, -11.1000239122, -0.577883159569, 0.61008842868, -1.94654022702]

        la=0
        ga=0

        alpha=111.528184073
        beta=-52.2644487109
    # for the horizontal polarizations
    if pol == 'HH':

        # omegas not used at the moment
        omega = np.zeros((11, 4))
        omega[:, 0] = [1.30653883096,-2.77086154074,10.6792861882,-4.04296669064,-0.172201666743,
                        20.4895916824,28.2856865516,-3.60143441597,-3.53935574111,-2.11695768022,-2.57805898849]
        omega[:, 1] = [-9.07176856257, -0.594867645776, 16.9815377306, -9.20238868219, -4.12397246171,
                       8.57886720397, -15.1439734434, -9.9811757434, 11.9861607453, -16.0530462, 7.93435940581]
        omega[:, 2] = [-0.973599, 180956, 0.586523978839, 12.9439063319, 6.20098098757, 0.301856868548,
                       17.643307099, 20.6983195925, 5.79854593024, -5.67640781126, 5.95289490539, 0.151056851685]
        omega[:, 3] = [-2.61087309812, -0.246776181361, 17.9261562541, 0.595882115891, -0.993509213443,
                       15.0224985357, 13.1833641617, 0.656338134446, 0.122736690257, 0.691577162612, 1.2664066483]

        la=0
        ga=0

        alpha=136.216953823
        beta=-66.9554922921

    return omega, la, ga, alpha, beta

def model_parameters_Hansen(pol):
    # the lambdas and gammas are from the thesis of Morten Wergeland Hansen (2011)

    if pol == 'VV':
        la=[ 0.02646023, -0.27992311,  0.03901895,  0.03138239,  0.00194489, -0.02517212]
        ga=[-3.69219776e+00,  8.27012402e+00,  7.81201844e-01, -9.35338914e-01, -4.67540331e+00, 9.34495947e+00,
            -6.07939433e-02, -4.12807395e-01, -4.61044394e+00, 8.26926310e+00, -1.18347371e+00, 1.64786167e-01,
            -4.80873920e-03, -8.05403419e+00, 1.55307234e+01, -7.98591797e+00]

        alpha=172.173142857
        beta=-78.2439714286

    # for the horizontal polarizations
    if pol == 'HH':
        la=[ 0.02658938, -0.28261188, 0.03939223, 0.02906584, 0.0015562, 0.14991736]
        ga=[  2.01426244, -4.86932659, 0.93860751, -0.08527215, 4.63192225, -10.42830276, 0.34076163,
              0.08067218, 5.09586525, -11.56549358, -0.12235861, 0.15975223, -1.52825403, 16.20119667,
           -48.59024429, 36.94240189]

        alpha=163.094428571
        beta=-77.2633642857

    return la, ga, alpha, beta

def cdop_forward(u10, phi, theta, pol, lambda_0):
    """!     ---------
    !     cdop_forward(v, phi, theta)
    !         inputs:
    !              v     in [m/s] wind velocity (always >= 0)
    !              phi   in [deg] angle between azimuth and wind direction
    !                    (= D - AZM)
    !              theta in [deg] incidence angle
    !              pol   polarization 'HH' or 'VV'
    !              lambda_0 wavelength
    !         output:
    !              CMOD5_N NORMALIZED BACKSCATTER (LINEAR)
    !
    !        Based on the thesis of Morten Wergeland Hansen
    !
    !
    !---------------------------------------------------------------------
       """
    theta=np.deg2rad(theta)
    phi=np.deg2rad(phi)
    phi[phi < np.pi]=2*np.pi-phi[phi < np.pi]

    la, gamma, alpha, beta=model_parameters_Hansen(pol)
    print(gamma[15])

    U1 = phi * la[4] + la[5]
    U2 = theta * la[0] + la[1]
    U3 = u10 * la[2] + la[3]

    G1=gamma[0]+U1*gamma[1]+U3*gamma[2]+U2*gamma[3]
    G2=gamma[4]+U1*gamma[5]+U3*gamma[6]+U2*gamma[7]
    G3=gamma[8]+U1*gamma[9]+U3*gamma[10]+U2*gamma[11]

    F1=1/(1+np.exp(-G1))
    F2=1/(1+np.exp(-G2))
    F3=1/(1+np.exp(-G3))

    X=gamma[12]+gamma[13]*F1+gamma[14]*F2+gamma[15]*F3

    F=1/(1+np.exp(-X))
    print(alpha)
    print(beta)
    print(X)

    df=alpha*F+beta
    print(df)

    #V=-lambda_0/2*df/np.sin(theta)
    #print(V)

    return df

def cdop_inverse_MonteCarlo(dopp, theta, phi, pol,est_dir=0):
    # this function uses a Monte Carlo for the wind speed and wind direction
    ##### not tested yet #######

    ## wind speed
    # let's get the approximate wind speed using A0
    # this is only precise if the sampling in azimuth is enough
    if est_dir == 0:
        v = np.arange(5, 62.5, 5)
        Delta = 1000
        ws = 0
        wdir = 0
        vdir = np.arange(0, 360, 10)
        # wind speed
        for i in range(0, len(v)):
            ## wind direction
            for j in range(0, len(vdir)):
                doppler_est = cdop_forward(v[i], vdir[j] - phi, theta, pol, lambda_0)
                if np.mean((dopp - doppler_est) ** 2) < Delta:
                    wdir = vdir[j]
                    ws = v[i]
                    Delta = np.mean((dopp - doppler_est) ** 2)

    ## wind speed
    # this is with a first estimate of the wind speed
    if est_dir != 0:
        v = np.arange(5, 62.5, 5)
        Delta = 1000
        ws = 0
        wdir = 0
        vdir = np.mod(est_dir + np.arange(-90, 90, 10), 360)
        # wind speed
        for i in range(0, len(v)):
            ## wind direction
            for j in range(0, len(vdir)):
                doppler_est = cdop_forward(v[i], vdir[j] - phi, theta, pol, lambda_0)
                if np.mean((dopp - doppler_est) ** 2) < Delta:
                    wdir = vdir[j]
                    ws = v[i]
                    Delta = np.mean((dopp - doppler_est) ** 2)

    doppler_est = cdop_forward(ws, wdir - phi, theta, pol, lambda_0)

    return ws, wdir, doppler_est



if __name__ == "__main__":
    from matplotlib import pyplot as plt

    # the azimuth dependence does not appear to be working, this might be an error in the implementation
    # better to try to obtain the parameters missing parameters in Mouche et al. (2012), so that we can implement it

    # make a look-up table for v only
    v=np.arange(10,50,2.5)
    theta = np.ones(len(v))*50
    phi = np.zeros(len(v))
    pol = 'VV'
    lambda_0 = 0.056
    Vdopp=cdop_forward(v, phi, theta, pol, lambda_0)

    plt.figure()
    plt.plot(v,Vdopp)
    plt.show()

    phi = np.zeros(len(v))
    v = np.ones(len(theta)) * 10
    theta=np.linspace(20,60,len(v))
    Vdopp = cdop_forward(v, phi, theta, pol, lambda_0)

    plt.figure()
    plt.plot(theta, Vdopp)
    plt.show()

    theta = np.ones(len(v))*30
    phi=np.linspace(0,360,len(v))
    Vdopp = cdop_forward(v, phi, theta, pol, lambda_0)

    plt.figure()
    plt.plot(phi, Vdopp)
    plt.show()
