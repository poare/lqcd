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


def pred(X,truths,T):
    # X at fixed two masses, T = oracle
    c,q=truths[0]
    ref=pair(c,q)
    def val(x):return np.array(invert(x[:,1]/x[:,0]-X[0,:,1]/X[0,:,0]+ref))
    q0=np.array(list(map(val,X)))
    out=[]
    for i in range(2,len(X)-1):
        a,b,d=X[i],X[i-1],X[i-2]
        values=np.array([T[i],2*T[i]-T[i-1],2*q0[i]-q0[i-1],val(2*a-b),3*T[i]-3*T[i-1]+T[i-2],val(3*a-3*b+d)])
        if i in [5,6]:print(i,values[:,1],T[i+1,1])
        out.append(abs(values-T[i+1]))
    out=np.array(out)
    print(np.median(out,axis=0),out.max(0))
if __name__=='__main__':pred(data[:,:,0],truths,truths)
