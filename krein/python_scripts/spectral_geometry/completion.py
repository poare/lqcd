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
    J=np.diag([1.,1.,1.,-1.,-1.,-1.])
    u=U[:,1]
    Q=np.eye(6)-np.outer(u,u.conj())
    a=min(levels[1,1:][levels[1,1:]>0])-.0002
    h=-max(levels[1,1:][levels[1,1:]<0])-.0002
    return b,U,J,A,u,Q,a,h,e
def complete(row,tol):
    b,U,J,A,u,Q,a,h,e=row
    r=(1/a+1/h)/2
    c=(1/a-1/h)/2
    Z=Q@A[:,[0,2]]
    Y=Q@U[:,[0,2]]
    W,T=np.linalg.qr(Z)
    D=(Y@np.linalg.inv(T)-c*W)/r
    B=W.conj().T@D
    mismatch=np.linalg.norm(B-B.conj().T)
    B=(B+B.conj().T)/2
    P=Q-W@W.conj().T
    E=P@D
    eta=2*np.sqrt(2)*tol/(min(a,h)*r*np.linalg.svd(T,compute_uv=False)[-1])+mismatch/2
    delta=2*eta
    rad=1+delta
    assert np.linalg.norm(B,2)<rad
    lo=-rad*P+E@np.linalg.solve(rad*np.eye(2)+B,E.conj().T)
    hi=rad*P-E@np.linalg.solve(rad*np.eye(2)-B,E.conj().T)
    assert np.linalg.eigvalsh(hi-lo)[0]>-1e-10
    mid=(lo+hi)/2+W@B@W.conj().T+E@W.conj().T+W@E.conj().T
    M=(np.eye(6)-Q)/e[1]+c*Q+r*mid
    g=min(a,h)
    eps=2*tol/(1-2*tol/abs(e[1]))
    N=r*((hi-lo)/2+delta*Q)+eps*((np.eye(6)-Q)/e[1]**2+Q/g**2)
    d,X=np.linalg.eigh((N+N.conj().T)/2)
    V=X*np.sqrt(np.maximum(d,0))
    return b,(M+M.conj().T)/2,V,J,c,r*(rad+delta)+eps/g**2

def check(row,tol,rad,n=4096):
    b,M,V,J,c,r=complete(row,tol)
    center=1/np.linalg.eigvals(M@J)
    for z in sorted(center,key=abs)[:2]:
        z=np.round(z,8)
        x=z+rad*np.exp(2j*np.pi*np.arange(n)/n)
        d=rad*np.pi/n
        R=np.linalg.inv(J/x[:,None,None]-M)
        def norm(A):return np.linalg.svd(A,compute_uv=False)[:,0]
        B=V.conj().T@R@V
        eta=d/(abs(x)*(abs(x)-d))
        g=eta*norm(R)
        y=abs(z)+rad
        ext=r*y/(1-abs(c)*y)
        K=norm(B)
        err=norm(V.conj().T@R)*norm(R@V)*eta/np.maximum(1-g,1e-20)
        print(tol,rad,z+b,np.round([g.max(),ext,K.max(),(K+err).max()],6),sum(abs(center-z)<rad))
if __name__=='__main__':
    for t,rad in [('3.927083',.001),('3.929167',.00006)]:
        row=prepare(t)
        for tol in [1e-10,1e-9,1e-8]:check(row,tol,rad*(1.5 if tol==1e-9 else 1))
