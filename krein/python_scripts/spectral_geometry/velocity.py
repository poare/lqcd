from scalar import *
def rates(frames,spacing=.00625):
    T=np.array([reference(t)[:2] for t in frames])
    FF=[flow(t) for t in frames]
    grid=np.round(.7+.00625*np.arange(208),6)
    assert all(set(grid)<=set(x[:,0]) for x in FF)
    F=np.array([x[np.searchsorted(x[:,0],grid)] for x in FF])
    print(len(grid))
    obs=[];pred=[]
    for i in range(1,len(frames)-1):
        m,a,w,p=fit(frames[i],12,.15)
        k=p.coef[3]/(2*a)
        l=5*p.coef[3]**2/(8*a*a)+p.coef[4]/(2*a)
        x=F[i,:,0]-m
        j=np.argmin(abs(x))
        assert np.max(abs(F[i+1,:,0]-F[i-1,:,0]))<1e-9
        g=(F[i+1,:,1]-F[i-1,:,1])/2
        y=np.array([j-1,j,j+1])
        g0,g1,g2=np.linalg.solve(np.vander(x[y],3,increasing=True),g[y])
        v0=g0/a
        v1=(g0+w*(g2+3*k*g1))*(1+4*l*w)/a
        c0=(g1+2*k*g0)/(2*a)
        u=abs(x)<.15
        G=P.fit(x[u],g[u],12).convert()
        t=sorted(p.roots(),key=abs)[:2]
        z=-G(np.array(t))/p.deriv()(np.array(t))
        cast=(t[1]-t[0])*(z[1]-z[0])/2
        obs.append((T[i+1]-T[i-1])/2)
        pred.append([c0,z.mean().real,v0,v1,cast.real])
    pred=np.array(pred);obs=np.array(obs)
    err=abs(pred-obs[:,[0,0,1,1,1]])/abs(obs[:,[0,0,1,1,1]])
    print(np.c_[obs[:5],pred[:5]])
    for e in [err[:6],err[6:]]:
        print(np.median(e,axis=0),e.max(0))
    print(T[:5])
if __name__=='__main__':rates(times)
