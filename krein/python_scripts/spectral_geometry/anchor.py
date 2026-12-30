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
def summary(est,i=0):
    r=np.arange(10)!=i
    diff=abs(est-truths)[r]
    return np.r_[np.median(diff,axis=0),np.max(diff,axis=0),sum((est[:,1]*truths[:,1]<0)&r)]
def box(L,r):
    from itertools import product
    A=[]
    for signs in product([-1,1],repeat=2):
        l=L+r*np.array(signs)
        m=masses-masses.mean()
        X=np.column_stack([l*m-1,l])
        A.append([np.linalg.det(X),*np.linalg.solve(X,2*m-l*m*m)])
    d,u,v=np.array(A).T
    if min(d)<=0<=max(d): return -np.inf,np.inf
    lo=0 if min(u)<=0<=max(u) else min(abs(u))**2/4
    return lo-max(v),max(abs(u))**2/4-min(v)
def verify():
    L=data[:,:,0,1]/data[:,:,0,0]
    L=L-L[0]+pair(*truths[0])
    for r in [1,3,8,10,20,40,80]:
        bounds=np.array([box(x,r) for x in L])
        print(r,sum(bounds.prod(axis=1)>0),sum((bounds[:,0]<=truths[:,1])&(truths[:,1]<=bounds[:,1])),bounds[7])
    global_test=np.array([[-1.,1.],[-1.,1.]])
    # center 0 and -0.5 with q = -1 and -0.75
    for c in [0.,-.5]:
        x=global_test[0]-c
        print(2*x/(x*x+1-c*c))
if __name__=='__main__':
    a=np.array(list(map(cubic,data)))
    for x in [a,a-a[0]+truths[0],values(),anchored(1),anchored()]:print(summary(x))
    for i in range(10):print(i,summary(anchored(1,i),i))
    verify()
    print(np.column_stack([truths,anchored(1),a]))
    import scalar
    dates=scalar.times
    truths=np.array([scalar.reference(t)[:2] for t in dates])
    for d in [.05,.10,.20,.30,.45]:
        masses=1.4+np.array([-d,d])
        data=np.array(list(map(sample,dates)))
        est=anchored(1)
        a=np.array(list(map(cubic,data)))
        for method in [est,a,a-a[0]+truths[0],values()]:
            diff=abs(method-truths)[1:]
            print(d,np.median(diff,axis=0),diff.max(0),sum(method[:,1]*truths[:,1]<0))
