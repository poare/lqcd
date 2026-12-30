import numpy as np
from signedgap import bound
def tight(z,a,b):
    x,y=z.real,z.imag
    m=(a+b)/2
    d=(a-b)/2
    h=d*(1-1j*x/y)
    ratio=np.hypot(abs(z),abs(h))/np.hypot(m,h.imag)
    mu=-d*(1-ratio)*abs(z)**2/(ratio*y*y)
    if mu<-b or mu>a:return None
    v=np.sqrt(np.array([mu+b,a-mu])/(a+b))
    A=np.diag([a,-b])
    w=((1-ratio)*h*v+ratio*A@v)/z
    assert abs(np.vdot(v,w).imag)<1e-10 and abs(np.linalg.norm(w)-1)<1e-10
    u=np.array([-v[1],v[0]])
    B=np.c_[v,u]
    c=np.vdot(v,w).real
    s=np.vdot(u,w)
    K=B@np.array([[c,s.conjugate()],[s,-c]])@B.T
    val=np.linalg.svd(A-z*K,compute_uv=False)[-1]
    assert abs(val-bound(z,a,b))<1e-10
    return val
rng=np.random.default_rng(777)
cnt=0
for i in range(1000):
    a,b=rng.uniform(.05,2,2)
    z=rng.uniform(.05,.99)*np.sqrt(a*b)*np.exp(1j*rng.uniform(.1,3))
    cnt+=tight(z,a,b)!=None
    A=np.diag([a,-b,2*a,-2*b])
    Q=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))[0]
    K=(Q*rng.uniform(-1,1,4))@Q.conj().T
    assert np.linalg.svd(A-z*K,compute_uv=False)[-1]>bound(z,a,b)-1e-12
print(cnt,tight(.00246023+.08050007j,.1066,.1474))
