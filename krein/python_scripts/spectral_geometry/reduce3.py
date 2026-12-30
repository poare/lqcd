from overlap import field
from scalar import base
import numpy as np
def norm2(x):
    return x.real*x.real+x.imag*x.imag
def reduce(a):
    # each input has 4096*12 or 4096 coordinates per row
    while a.shape[-1]>3:
        a=a[...,0::2]+a[...,1::2]
    if a.shape[-1]==1:return a[...,0]
    if a.shape[-1]==2:return a[...,0]+a[...,1]
    return (a[...,0]+a[...,1])+a[...,2]
def batch(a):return reduce(a.reshape(a.shape[:-2]+(-1,)))
def combine(a):
    return reduce(np.stack(a,axis=-1))
def scalar(f):
    return combine([batch(a) for a in f])
def audit():
    root=base/'702/U_smr_3.929167'
    files=[field(root/f'evecfield_{x}_0') for x in ('-1.400000','-1.406250','-1.412500')]
    def chunks():
        for i in range(0,len(files[0]),4096):
            yield np.array([x[i:i+4096] for x in files],complex)
    n=np.sqrt(scalar(norm2(X) for X in chunks()))
    o=scalar(X*X[1].conj() for X in chunks())*(1/(n*n[1]))
    print("norm error, overlaps",max(abs(n-1)),o)
    assert max(abs(n-1))<1e-12 and min(abs(o.real))>.9999
    e=np.array([.000150657946815,.0001524111650178,.0001473286348654])
    j=np.repeat([1.,-1.],6)
    t=np.array([-.00625,0.,.00625])
    K=np.array([[0,-6.5,84.5],[1.,0.,-169.],[0.,6.5,84.5]])
    C=K*o.conj()[:,None]*(1/norm2(o))[:,None]
    C[1,:]=K[1,:]
    sub=np.array([0.,-.000021613,-.000575885,-.000005])
    p=[];s=[];y=[];g=[];peak=0.
    for X in chunks():
        U=X*(1/n)[:,None,None]
        A=U*(e[:,None,None]+t[:,None,None]*j)
        def times(B):
            return (C[0,:,None,None]*B[0]+C[1,:,None,None]*B[1])+C[2,:,None,None]*B[2]
        v=times(U)
        R=np.zeros((4,4096,12),complex)
        R[:3]=times(A)
        R[1:]-=.08125*j*v
        p.append(np.array([[batch((a.conj()*b).real) for b in R] for a in v]))
        R[1:]-=sub[1:,None,None]*v[0]
        y.append(batch(norm2(R[1:])))
        z=reduce(norm2(v))
        s.append(reduce(z))
        g.append(reduce(z*z))
        peak=max(peak,z[0].max())
    a=combine(p)
    coeff=np.array([sum(a[i,k] for i,k in np.ndindex(a.shape) if i+k==l) for l in range(6)])
    Y=np.sqrt(combine(y))
    v=np.sqrt(combine(s))
    b=(5*combine(g)/3)**.25
    print(coeff,Y,v,b,peak)
    assert abs(coeff[1])<.0000218 and coeff[2]<-.0005755 and sum(abs(coeff[3:]))<.0000064
    assert sum(Y)<.000939 and sum(v[1:])<.1198
    print("fourth powers",combine(g))
    assert np.all(combine(g)<np.array([.01369,3.26e-7,8.08e-12]))
    assert b[0]<.3888 and sum(b[1:])<.0295 and peak<.03645
    assert abs(C).sum()-1<351.5
if __name__=='__main__':audit()
