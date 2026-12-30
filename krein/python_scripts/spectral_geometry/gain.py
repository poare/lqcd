import numpy as np
from reverse import extract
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

def projected(row):
    low,high,m,E,M,G,U,V=row
    d=high-low
    L,s,T=np.linalg.svd(U,full_matrices=False)
    k=sum(s*s>1e-10)
    R=T[:k]/s[:k,None]
    y=R@np.r_[0,d,E*G[2:,1]+(m-low)*M[2:,1]]
    loss=np.linalg.norm(R,2)*np.linalg.norm([1e-8,1e-8]+[1e-10]*len(E))
    w=(U[:,1]-M[0,1]*U[:,0])/d
    q=V[:,1]
    w,q=L[:,:k].conj().T@w,L[:,:k].conj().T@q
    return lambda A,B:max(0,np.linalg.norm(w-A*q-B*y)-B*loss)**2
def bounds(a,n,U,eps,sign,test):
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
    def floor(t,z):
        B,C,D=-b,-g/t**3,-g/t**2
        vals=[B,D/z**2]
        if B*z>C and D>C*z:
            x=(D-C*z)/(B*z-C)
            vals.append((B*x*x+2*C*x+D)/(x+z)**2)
        return min(vals)
    add=min(floor(u,v),floor(v,u))*n*eps**2
    add2=min(floor(u,v),floor(v,u))*test(sign*(v-u),u*v)
    k=np.sqrt(3)-1
    v=max(z.real for z in np.roots([U,0,-(1+(1/k**2-1)/(1+k)),a*(1/k**2-1)/(1+k)]) if abs(z.imag)<1e-9)
    u=k*v
    t=(1-a/v)/(1+k)
    g=-u**4/(1+k**3)
    c=2*g/v**3;d=-3*g/v**2
    assert 0<t<1 and (t*u*u+(1-t)*v*v)<n
    assert abs(t*u*u-(c*a+d+g*U))<1e-9
    return [p,p+add,p+add2]
def run():
    rows=[]
    for i,eps in zip([1886,1888,1891],[.3006,.3809,.4176]):
        t=f'{i/480:.6f}'
        z,M,G=extract(t)
        assert max(abs(z.imag))<1e-7
        l,j=np.argsort(z.real)
        L=z[j].real
        d=L-z[l].real
        a=(G[j,j]/M[j,j]).real/d
        n=(1-abs(M[l,j])**2/(M[l,l]*M[j,j]).real)/d**2
        U=16-(4-L)**2+d*d
        test=projected(load(t))
        def both(U):return np.array([bounds(s*a,n,U,eps,s,test) for s in [1,-1]])
        print(t,both(U),both(4*.58+d*d) if not rows else '')
        rows.append(both(U))
    print(np.min(rows,axis=0),np.max(rows,axis=0))
if __name__=='__main__':run()
