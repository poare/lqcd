from completion import *
def attack(row,t0,n=4000):
    b,U,J,A,u,Q,a,h,e=row
    X,T=np.linalg.qr(U,mode="complete")
    V=X[:,:3]
    W=X[:,3:]
    Y=A@np.linalg.inv(T[:3])
    B=V.conj().T@Y
    B=(B+B.conj().T)/2
    E=W.conj().T@Y
    R=V@B@V.conj().T+W@E@V.conj().T+V@E.conj().T@W.conj().T
    H=R+(b-4)*J
    B=V.conj().T@H@V
    E=W.conj().T@H@V
    lo=-4*np.eye(3)+E@np.linalg.solve(4*np.eye(3)+B,E.conj().T)
    hi=4*np.eye(3)-E@np.linalg.solve(4*np.eye(3)-B,E.conj().T)
    F=np.linalg.cholesky((hi-lo)/2)
    rng=np.random.default_rng(123)
    G=np.linalg.qr(rng.normal(size=(n,3,3))+1j*rng.normal(size=(n,3,3)))[0]
    z=rng.uniform(-1,1,(n,1,3))
    C=(hi+lo)/2+F@((G*z)@G.conj().transpose(0,2,1))@F.conj().T
    Z=R+W@(C-(b-4)*W.conj().T@J@W)@W.conj().T
    t=np.linalg.eigvalsh(Z)
    mask=(((t<a)&(t>-h)).sum(1)==1)
    Z=Z[mask]
    print("kept",len(Z),"residual",np.max(np.linalg.norm(Z@U-A,axis=1)))
    lam=np.linalg.eigvals(J@Z)
    z=np.take_along_axis(lam,np.argsort(abs(lam),axis=1)[:,:2],axis=1)
    keep=abs(z.sum(1).imag)<1e-10
    print("pair",sum(keep))
    z=z[keep];Z=Z[keep]
    q=((z[:,1]-z[:,0])**2/4).real
    m=z.mean(1).real+b
    from scalar import flow
    f=flow(t0)
    trial=[np.argmin(q),np.argmax(q),np.argmin(m),np.argmax(m)]
    print("spread",np.ptp(q),np.ptp(m))
    for loc in [.0125,.025,.05,.075]:
        w=b+loc
        e0=f[np.argmin(abs(w-f[:,0])),1]
        mat=Z-loc*J
        H=np.linalg.eigvalsh(mat)
        vals=H[np.arange(len(H)),np.argmin(abs(H),axis=1)]
        print(loc,np.round([np.ptp(vals[trial]),np.ptp(vals),np.min(abs(vals-e0)),np.min(abs(vals[trial]-e0))],12))
    assert np.max(np.abs(np.linalg.eigvalsh(Z[trial]+(b-4)*J)))<4.00000001
if __name__=='__main__':
    for t in ['3.925000','3.927083','3.929167']:attack(prepare(t),t)
