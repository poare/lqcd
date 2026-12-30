import numpy as np
from completion import complete
rng=np.random.default_rng(739)
def unit(n):
    return np.linalg.qr(rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)))[0]
g=np.diag([1.,1.,1.,-1.,-1.,-1.])
worst=np.inf
for i in range(100):
    V=unit(6)
    H=(V*np.array([.003,.5,.7,-.6,-.95,1.]))@V.conj().T
    d=np.array([-.02,0,.02])
    A=[np.linalg.eigh(H-x*g) for x in d]
    e=np.array([z[np.argmin(abs(z))] for z,_ in A])+1e-10
    U=np.array([v[:,np.argmin(abs(z))] for z,v in A]).T
    u=U[:,1]
    Q=np.eye(6)-np.outer(u,u.conj())
    b,M,W,J,c,r=complete((0,U,g,U*e+g@U*d,u,Q,.49,.59,e),2e-10)
    N=W@W.conj().T
    for s in [-1,1]:
        worst=min(worst,np.linalg.eigvalsh(N+s*(M-np.linalg.inv(H)))[0])
print(worst)
