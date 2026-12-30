from pathlib import Path
import numpy as np
base=Path.home()/'Dropbox (Personal)/research/multigrid/wilson_specflow'
dates=[f'{3+i/80:.6f}' for i in range(10)]
masses=np.array([.75625,.7625])
def truth(t):
    v=np.loadtxt(base/'702_3/EvalImNormSmall'/('U_smr_'+t)/'eval_cmplx.final')
    v=v[:,0]+1j*v[:,1]
    z=v[np.argsort(abs(v-.7595))[:2]]
    return z.mean().real,((z[0]-z[1])**2/4).real
def sample(t):
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    return np.array([f[np.isclose(f[:,0],-m),1:]*[1,-1] for m in masses])
def invert(L):
    # 2/L = (m-c)-q/(m-c)
    # q=m^2-2m/L + c(2/L-2m)+c^2
    A=masses**2-2*masses/L
    B=2/L-2*masses
    c=-np.diff(A)[0]/np.diff(B)[0]
    q=(masses-c)**2-2*(masses-c)/L
    return c,q.mean()
def pair(c,q):
    x=masses-c
    return 2*x/(x*x-q)
def cubic(data):
    from numpy.polynomial import Polynomial as P
    (u,s),(v,t)=data[:,0]
    d=np.diff(masses)[0]
    p=P([u,s*d,3*(v-u)-d*(2*s+t),2*(u-v)+d*(s+t)])
    z=masses[0]+d*np.array(sorted(p.roots(),key=lambda x:abs(x-.5))[:2])
    return z.mean().real,((z[0]-z[1])**2/4).real
data=np.array(list(map(sample,dates)))
truths=np.array(list(map(truth,dates)))
def anchored(n=10,i=0):
    L=(data[:,:,:n,1]/data[:,:,:n,0]).sum(axis=2)
    return np.array(list(map(invert,L-L[i]+pair(*truths[i]))))
def values(i=0):
    c,q=truths[i]
    p=data[:,:,0,0]/data[i,:,0,0]*((masses-c)**2-q)
    C=(masses.mean()-np.diff(p,axis=1)[:,0]/(2*np.diff(masses)[0]))
    return np.column_stack([C,(masses[0]-C)**2-p[:,0]])


def poly(m,D,T,cal=True):
    b=.759375
    h=.00625
    t=(m-b)/h
    p=(m-T[0,0])**2-T[0,1]
    a=D[:,:,0]
    s=D[:,:,1]
    Y=a/a[0]*p if cal else a
    L=s/a-s[0]/a[0]+2*(m-T[0,0])/p if cal else s/a
    G=np.vander(t,2*len(m),increasing=True)
    B=np.vstack([G,np.c_[np.zeros(len(m)),G[:,:-1]*np.arange(1,2*len(m))]])
    coeff=np.linalg.solve(B,np.c_[Y,h*Y*L].T)
    roots=np.array([np.polynomial.polynomial.polyroots(c) for c in coeff.T])
    z=np.take_along_axis(roots,np.argsort(abs(roots),axis=1)[:,:2],axis=1)
    return np.c_[b+h*z.mean(axis=1).real,(h**2*np.diff(z,axis=1)**2/4).real]

for extra in [[.75],[.76875],[.75,.76875]]:
    masses=np.array([.75625,.7625]+extra)
    X=np.array(list(map(sample,dates)))
    for choice in [0,1,2]:
        res=[]; ids=[]
        for i,(c,q) in enumerate(truths):
            p=(masses-c)**2-q
            D=X[:,:,0].copy()
            if choice:
                for j in range(2,len(masses)):
                    k=j-2
                    z=X[i,j,:,0]/p[j]
                    z0=X[i,k,0,0]/p[k]
                    r=X[i,j,:,1]/X[i,j,:,0]-2*(masses[j]-c)/p[j]
                    r0=X[i,k,0,1]/X[i,k,0,0]-2*(masses[k]-c)/p[k]
                    score=abs(np.log(abs(z/z0)))+.00625*abs(r-r0)
                    a=np.argmin(np.where(z*z0>0,score,np.inf))
                    if choice==2:
                        positive=np.flatnonzero(X[i,j,:,0]>0)
                        a=positive[int(masses[j]<.75625)]
                    ids.append(a)
                    D[:,j]=X[:,j,a]
            T=np.roll(truths,-i,axis=0)
            P=poly(masses,np.roll(D,-i,axis=0),T)
            res.extend(np.c_[abs(P-T),P[:,1]*T[:,1]<0][1:])
        R=np.array(res)
        print(extra,choice,set(ids),R.max(0),np.median(R,axis=0),sum(R[:,2]))
