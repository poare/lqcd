from overlap import field
def stable(files):
    X=list(map(field,files))
    m=len(X)
    R=[np.empty((0,m),complex) for _ in range(2)]
    for i in range(0,len(X[0]),4096):
        a=np.array([v[i:i+4096] for v in X],complex)
        for j,b in enumerate([a[:,:,:6],a[:,:,6:]]):
            z=b.reshape(m,-1).T
            R[j]=np.linalg.qr(np.vstack([R[j],z]),mode='r')
    U=np.vstack(R)
    U/=np.linalg.norm(U,axis=0)
    V=U.copy()
    V[m:]*=-1
    return U,V

from overlap import field
from scalar import base,times
import numpy as np
def pair(t):
    if float(t)>=3.5:
        shifted=float(t)<3.927
        folder=base/'702_3'/('EvalNormSmall' if shifted else 'EvalImNormSmall')/(('' if t=='3.950000' else '702_')+'U_smr_'+t)
        tag=('-1.870000' if t=='3.922917' else '-1.400000') if shifted else '0.000000'
        ev=np.loadtxt(folder/'eval_cmplx.final')
        ev=ev[:,0]+1j*ev[:,1]+1.4*shifted
        i=np.flatnonzero((ev.real>1)&(ev.real<2))
        i=i[np.argsort(abs(ev[i].imag))[:2]]
        i=i[np.argsort(ev[i].imag if shifted else ev[i].real)]
    else:
        shifted=t in ['3.270833','3.087500','3.100000']
        first=t=='3.270833'
        folder=base/'702_3'/('EvalNormSmall/702_' if first else 'EvalImNormSmall/') 
        folder=folder.parent/(folder.name+'U_smr_'+t) if first else folder/('U_smr_'+t)
        tag='-0.880000' if first else '0.000000'
        ev=np.loadtxt(folder/'eval_cmplx.final')
        ev=ev[:,0]+1j*ev[:,1]+.88*first
        i=[0,1] if first else ([3,1] if t=='3.300000' else [3,4])
    files=[folder/f'evecfield_{tag}_{j}' for j in i]
    if not all(f.exists() for f in files):return

    return files
from scalar import fit
def sample(t):
    paths=sorted((base/'702'/('U_smr_'+t)).glob('evecfield_*_0'))
    return paths,np.array([-float(p.name.split('_')[1]) for p in paths])
def poly(t,X,m):
    m0,a,q,p=fit(t,12,.15)
    h=max(abs(m-m0))
    T=np.vander((m-m0)/h,len(m),increasing=True)
    def coeff(b):
        return np.linalg.solve(T,(X/(b.conj()@X)).T)/h**np.arange(len(m))[:,None]
    center=coeff(X[:,np.argmin(abs(m-m0))])[0]
    center/=np.linalg.norm(center)
    return coeff(center),q,-p.coef[3]/a
def check(t,ref):
    paths,m=sample(t)
    if len(m)==7:paths,m=paths[2:5],m[2:5]
    other,r=sample(ref)
    U,V=stable(pair(t)+paths+other)
    W,q,k=poly(t,U[:,2:5],m)
    Z,_,_=poly(ref,U[:,5:],r)
    u,x,y=W
    b=np.vdot(Z[0],u)
    z=Z[3]*b/abs(b)
    Q=np.linalg.qr(U[:,:2])[0]
    def g(Y):
        return np.linalg.eigvalsh(2*Y[:len(paths)+len(other)+2].conj().T@Y[:len(paths)+len(other)+2]-np.eye(2))
    def errors(A):
        B=np.linalg.qr(A)[0]
        return [np.linalg.norm(B-Q@(Q.conj().T@B),2),max(abs(g(Q)-g(B)))]
    print(t,q,abs(b),np.array([errors(B) for B in [np.c_[u,x],np.c_[u+q*y,x-q*k*y],np.c_[u+q*y,x+q*(z-k*y)],np.c_[u+q*y,x-q*(z+k*y)]]]),flush=True)
for t in times[:3]+[times[6],times[9]]:check(t,'3.929167')
