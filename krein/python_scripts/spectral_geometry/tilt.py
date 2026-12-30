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

def tilted(data,truths,masses,i=0):
    d=np.diff(masses)[0]
    x=masses-truths[i,0]
    p=x*x-truths[i,1]
    L=d*(data[:,:,1]/data[:,:,0]-data[i,:,1]/data[i,:,0]+2*x/p)
    Y=data[:,:,0]/data[i,:,0]*p/d**2
    rows=[]
    for l,y in zip(L,Y):
        w=l
        A=np.array([[-w[0]*0+1,-w[0]],[1-w[1],-w[1]]])
        U,V=np.linalg.solve(A,[0,w[1]-2])
        z=0.
        for k in range(10):
            a,b=y*[1,np.exp(-z)]
            s,t=np.array([a,b])*(l-z)
            R=s+t-2*(b-a)
            z+=R/(a-b+t)
        a,b=y*[1,np.exp(-z)]
        s,t=np.array([a,b])*(l-z)
        K=(t-s)/2
        center=-s/(2*K)
        rows.append([masses[0]-U*d/2,d*d*(U*U/4-V),masses[0]+d*center,d*d*(center**2-a/K),z,K])
    return np.array(rows)
def summary(d,T,m,i=0):
    v=tilted(d,T,m,i)
    errs=np.delete(abs(v[:,:4]-np.tile(T,(1,2))),i,axis=0)
    print(np.median(errs,axis=0),np.max(errs,axis=0),np.sum(v[:,[1,3]]*T[:,1:]<0,axis=0),v[:,4:].min(0),v[:,4:].max(0))
    return v
v=summary(data[:,:,0],truths,masses)
print(v[:,[1,3,4]],truths[:,1])
from reverse import times,extract,flow
def ev2():
    T=[]
    for t in times:
        z=extract(t)[0]
        T.append([z.real.mean(),((z[1]-z[0])**2/4).real])
    for m in [[1.2,1.6],[.95,1.85],[1.35,1.45]]:
        d=[]
        for t in times:
            f=flow(t)
            d.append(f[np.argmin(abs(f[:,0,None]-m),axis=0),1:])
        summary(np.array(d),np.array(T),np.array(m))
ev2()
