import numpy as np
from reverse import extract
def bounds(a,n,U):
    assert a*a*U<1 and n*U>1
    r=np.sqrt(n-a*a)
    l,h=0.,(1-a/np.sqrt(n))/2
    for _ in range(70):
        p=(l+h)/2
        u=r*np.sqrt((1-p)/p)-a
        v=r*np.sqrt(p/(1-p))+a
        if p/u**2+(1-p)/v**2>U:l=p
        else:h=p
    A=np.array([[x*x,x,1,1/x**2] if i==0 else [2*x,1,0,-2/x**3] for x in [-u,v] for i in [0,1]])
    b,c,d,g=np.linalg.solve(A,[1,0,0,0])
    assert b<0 and g<0 and abs(b*n+c*a+d+g*U-p)<1e-9
    k=np.sqrt(3)-1
    v=max(z.real for z in np.roots([U,0,-(1+(1/k**2-1)/(1+k)),a*(1/k**2-1)/(1+k)]) if abs(z.imag)<1e-9)
    u=k*v
    t=(1-a/v)/(1+k)
    g=-u**4/(1+k**3)
    c=2*g/v**3;d=-3*g/v**2
    assert 0<t<1 and (t*u*u+(1-t)*v*v)<n
    assert abs(t*u*u-(c*a+d+g*U))<1e-9
    return [p,t*u*u/n]
def run():
    rows=[]
    for i in range(1886,1906):
        t=f'{i/480:.6f}'
        z,M,G=extract(t)
        assert max(abs(z.imag))<1e-7
        l,j=np.argsort(z.real)
        L=z[j].real
        d=L-z[l].real
        a=(G[j,j]/M[j,j]).real/d
        n=(1-abs(M[l,j])**2/(M[l,l]*M[j,j]).real)/d**2
        U=16-(4-L)**2+d*d
        def both(U):return np.array([bounds(s*a,n,U) for s in [1,-1]])
        if not rows:print(t,a,n,U,both(U),both(4*.58+d*d))
        rows.append(both(U))
    print(np.min(rows,axis=0),np.max(rows,axis=0))
if __name__=='__main__':run()
