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

from scalar import base,reference
import numpy as np
from numpy.polynomial import Polynomial as P
def prepare(t):
    path=base/'702'/('U_smr_'+t)
    files=sorted(path.glob('evecfield_*_0'))
    k=len(files)//2
    files=files[k-1:k+2]
    m=np.array([-float(v.name.split('_')[1]) for v in files])
    f=np.loadtxt(path/'eval.dat')
    levels=np.array([f[f[:,0]==-x,1] for x in m])
    U,V=stable(files)
    e=levels[:,0]
    gap=min(abs(levels[1,1:]))
    b=m[1]
    A=U*e+V*(m-b)
    B=np.linalg.inv(np.vander(m-b,3,increasing=True)).T/(U[:,1].conj()@U)[:,None]
    L=U@B
    R=np.c_[A@B,np.zeros(len(U))]-np.c_[np.zeros(len(U)),V@B]
    S=L.conj().T@R
    p=P(np.array([sum(S[i,j] for i,j in np.ndindex(S.shape) if i+j==k) for k in range(6)]).real)
    return b,gap,p,R,B,L

def score(gap,p,R,B,L,x,r,tol):
    K=P([x,1])
    w=r**np.arange(6)
    F=abs(p(K).coef)*w
    def bound(A,q=2):
        T=np.array([(K**i).coef.tolist()+[0]*(A.shape[1]-1-i) for i in range(A.shape[1])])
        return np.linalg.norm(A@T,ord=q,axis=0)@w[:A.shape[1]]
    delta=tol*bound(B,1)
    cost=delta*max(bound(L),bound(L.conj()))
    g=gap-abs(x)-r
    err=cost+(bound(R)+delta)*(bound(R.conj())+delta)/g if g>0 else np.inf
    return 2*F[1]-sum(F),err
def test(t):
    b,gap,p,R,B,L=prepare(t)
    gap=np.floor(gap*1e4)/1e4-.0001
    c,Q=reference(t)[:2]
    truth=c+np.array([-1,1])*np.emath.sqrt(Q)-b
    print(t,b,gap)
    for x in sorted(p.roots(),key=abs)[:2]:
        if abs(x)>=gap:continue
        x=np.round(x,8)
        r=.005 if abs(x.imag)>.01 else .0002
        print(x+b,min(abs(x-truth)),r,[score(gap,p,R,B,L,x,r,tol) for tol in [1e-9,1e-8]])
if __name__=='__main__':
    for t in ['3.925000','3.927083','3.929167']:test(t)
