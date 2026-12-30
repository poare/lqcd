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
def limit(row,indices,cut=1e-10,reverse=False,tol=1e-8):
    low,high,m,E,M,G,U,V=row
    if reverse:
        ix=[1,0]+list(range(2,len(M)))
        M,G=M[np.ix_(ix,ix)],G[np.ix_(ix,ix)]
        low,high=high,low
        U,V=U[:,ix],V[:,ix]
    d=high-low
    w=np.zeros(len(M),complex)
    w[:2]=[-M[0,1]/d,1/d]
    n=np.vdot(w,M@w).real
    a=G[1,1].real/d
    idx=[0,1]+[j+2 for j in indices]
    L,s,T=np.linalg.svd(U[:,idx],full_matrices=False)
    keep=s**2>cut
    R=T[keep]/s[keep,None]
    q=L[:,keep].conj().T@V[:,1]
    y=R@np.r_[0,d,(E*G[2:,1]+(m-low)*M[2:,1])[indices]]
    b=L[:,keep].conj().T@(U@w)
    def off(v): return v-q*(np.vdot(q,v)/np.vdot(q,q))
    y=off(y)
    b=off(b)
    val=np.linalg.norm(b-y*(np.vdot(y,b)/np.vdot(y,y)))/np.sqrt(n)
    err=np.linalg.norm(R,2)*np.linalg.norm([tol,tol]+[1e-10]*len(indices))
    loss=err/(np.linalg.norm(y)-err) if np.linalg.norm(y)>err else np.inf
    return np.round([a,n,len(y),np.linalg.norm(y),val,loss,val-loss],7)
def synthetic():
    # Two-mode fold plus a coupling to spectator levels
    rng=np.random.default_rng(917)
    for dim in (2,6,12):
        J=np.diag([1.,-1.]*(dim//2))
        A=np.diag(np.arange(dim,dtype=float)+1)
        A[:2,:2]=[[1.,.70],[.70,1.]]
        if dim>2:
            Z=rng.normal(size=(dim,dim))+1j*rng.normal(size=(dim,dim))
            A=A+.03*(Z+Z.conj().T)
        ev,X=np.linalg.eig(J@A)
        i=np.argsort(abs(ev))[:2]
        i=i[np.argsort(ev[i].real)]
        assert np.max(abs(ev[i].imag))<1e-10
        l,h=ev[i].real
        m=np.linspace(l,h,9)[1:-1]
        E=[]
        Y=[]
        for t in m:
            e,Q=np.linalg.eigh(A-t*J)
            E.append(e[0])
            Y.append(Q[:,0])
        U=np.column_stack([X[:,i],*Y])
        V=J@U
        M=U.conj().T@U
        G=U.conj().T@V
        w=(U[:,1]-M[0,1]*U[:,0])/(h-l)
        q=V[:,1]
        T=np.column_stack([q,(A-l*J)@q])
        full=np.linalg.norm(w-T@np.linalg.lstsq(T,w,rcond=None)[0])/np.linalg.norm(w)
        lower=limit((l,h,m,np.array(E),M,G,U,V),list(range(7)),tol=0)[4]
        print(dim,lower,full)
        assert lower<=full+1e-6
synthetic()
for t in ['3.929167','3.933333','3.939583']:
    row=load(t)
    for rev in [False,True]:
        for idx,cut in [([0,3,6],1e-10),(list(range(7)),1e-8),(list(range(7)),1e-10),(list(range(7)),1e-12)]:
            print(limit(row,idx,cut,rev))
