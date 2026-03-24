import numpy as np

def ww3_spec_from_moments(moments_ds,ndirs):
#def ww3_spec_from_moments(a1,a2,b1,b2,en,ndirs):

# This function calculates the Maximum Entropy Method estimate of
# the Directional Distribution of a wave field. Lygre & Krogstad, JPO V16 1986
# 
# NOTE: The normalized directional distribution array (NS) and the Energy
# array (NE) have been converted to a geographic coordinate frame in which
# direction is direction from.
# 
# From https://github.com/ardhuin/OPTOOLS/blob/main/MATLAB/MEM_calc.m and translated to python

    deg2r = np.pi/180

    # get a's and b's from th's and sth's
    th1m    = moments_ds.th1m.values
    th2m    = moments_ds.th2m.values
    sth1m   = moments_ds.sth1m.values
    sth2m   = moments_ds.sth1m.values
 
    m1 = np.abs(1 - 0.5*(sth1m*deg2r)**2)
    m2 = np.abs(1 - 2*(sth2m*deg2r)**2)

    a1 = np.cos(th1m*deg2r)*m1
    b1 = np.sin(th1m*deg2r)*m1
    a2 = np.cos(2*th2m*deg2r)*m2
    b2 = np.sin(2*th2m*deg2r)*m2

    # switch to Krogstad notation
    d1 = a1
    d2 = b1
    d3 = a2
    d4 = b2
    c1 = d1 + d2*1j
    c2 = d3 + d4*1j
    p1 = (c1 - c2*np.conj(c1))/(1-np.abs(c1)**2)
    p2 = c2 - c1*p1
    x1 = 1 - p1*np.conj(c1) - p2*np.conj(c2)

    # define directional domain, this is still in Datawell convention
    dtheta = 360/ndirs
    dthetar = dtheta*np.pi/180
    direc = np.arange(0,360,dthetar)

    # get distribution with "dtheta" degree resolution (still in right hand system)
    # S[:, n] is the directional distribution across all frequencies (:) and directions (n).
    nfreqs = x1.shape[0]
    S = np.zeros((nfreqs,ndirs))
    for n in range(0,len(direc)):
        alpha=direc[n]*deg2r
        e1 = np.cos(alpha) - 1j*np.sin(alpha)
        e2 = np.cos(2*alpha) - 1j*np.sin(2*alpha)
        y1 = np.abs(1 - p1*e1 - p2*e2)**2 
        S[:,n] = x1/y1
    S = np.real(S)

    # normalize each frequency band by the total across all directions
    # so that the integral of S(theta:f) is 1. Sn is the normalized directional
    # distribution
    tot = np.sum(S,axis=1)*dthetar
    Sn = S / tot

    # calculate energy density by multiplying the energies at each frequency
    # by the normalized directional distribution at that frequency
    E = Sn * en

    # for f in range(0,nfreqs):
	# 	Sn[:,f,:,:]=Sr[:,f,:,:]/tot[f,:,:]
	# 	E[:,f,:,:]=Sn[:,f,:,:]*en[f,:,:]

    # convert to a geographic coordinate frame
    ndirec = np.abs(direc-360)
    # convert from direction towards to direction from
    ndirec = ndirec + 180
    ndirec[ndirec>=360] = ndirec - 360
    # ia=find(ndirec >= 360);
    # ndirec(ia)=ndirec(ia)-360;

    # the Energy and distribution arrays now don't go from 0-360.
    # They now go from 180-5 and then from 360-185. Create new Energy and
    # distribution matrices that go from 0-360.
    NE = np.zeros_like(E)
    NS = np.zeros_like(Sn)

    for ii in range(len(direc)):
        ia = np.where(ndirec == direc[ii])[0]
        if ia.size != 0:
            NE[:, ii] = E[:, ia]
            NS[:, ii] = Sn[:, ia]
        else:
            print("\n Error converting to geographic coordinate frame !!!")

    return NS, NE

    # for ii=1:length(direc);
    #     ia=find(ndirec==direc(ii));
    #     if isempty(ia) ~= 1,
    #         NE(:,ii)=E(:,ia);
    #         NS(:,ii)=Sn(:,ia);
    #     else
    #         fprintf(1,'\n !!! Error converting to geographic coordinate frame !!!');
    #     end
    # end
