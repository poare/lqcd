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

from overlap import grams
from scalar import flow,base
import numpy as np
def load(t):
    root=base/'702_3/EvalImNormSmall'/('702_U_smr_'+t)
    z=np.loadtxt(root/'eval_cmplx.final')
    i=np.flatnonzero((z[:,0]>1)&(z[:,0]<2)&(abs(z[:,1])<1e-8))
    assert len(i)==2
    i=i[np.argsort(z[i,0])]
    low,high=z[i,0]
    files=[root/f'evecfield_0.000000_{j}' for j in i]
    paths=sorted((base/'702'/('U_smr_'+t)).glob('evecfield_*_0'))
    m=np.array([-float(p.name.split('_')[1]) for p in paths])
    U,V=stable(files+paths)
    M,G=U.conj().T@U,U.conj().T@V
    a,e,s=flow(t).T
    E=np.interp(m,a,e)
    assert np.max(abs(np.diag(G)[2:]+np.interp(m,a,s)))<1e-9
    print(t,low,high,M[0,1],G[:2,:2],flush=True)
    return low,high,m,E,M,G,U,V

from scalar import fit,predict
def check(t):
    low,high,m,E,M,G,U,V=load(t)
    m0,a,q,p=fit(t,12,.15)
    c=-p.coef[3]
    X=U[:,2:]
    h=max(abs(m-m0))
    T=np.vander((m-m0)/h,7,increasing=True)
    def coeff(b):
        return np.linalg.solve(T,(X/(b.conj()@X)).T)/h**np.arange(7)[:,None]
    center=coeff(X[:,np.argmin(abs(m-m0))])[0]
    center/=np.linalg.norm(center)
    W=coeff(center)
    u,x,y,z=W[:4]
    def orth(A):return np.linalg.qr(A)[0]
    Q=orth(U[:,:2])
    def g(Y):
        return np.linalg.eigvalsh(2*Y[:len(M)].conj().T@Y[:len(M)]-np.eye(2))
    def errors(A):
        B=orth(A)
        return [np.linalg.norm(B-Q@(Q.conj().T@B),2),max(abs(g(Q)-g(B)))]
    delta,r,_=predict(t,12,.15)[-1]
    roots=delta+np.array([-1,1])*np.sqrt(r)
    interp=W.T@np.vander(roots-m0,7,increasing=True).T
    print(m,m0,q,roots,np.array([errors(B) for B in [np.c_[u,x],np.c_[u+q*y,x+q*(z-c*y/a)],interp]]),flush=True)
for t in ['3.929167','3.933333','3.939583']:check(t)
