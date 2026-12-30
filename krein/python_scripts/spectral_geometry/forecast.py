from scalar import *
def rates(frames,spacing=.00625):
    T=np.array([reference(t)[:2] for t in frames])
    FF=[flow(t) for t in frames]
    grid=np.round(.7+.00625*np.arange(208),6)
    assert all(set(grid)<=set(x[:,0]) for x in FF)
    F=np.array([x[np.searchsorted(x[:,0],grid)] for x in FF])
    print(len(grid))
    out=[]
    for i in range(1,len(frames)-1):
        m,a,w,p=fit(frames[i],12,.15)
        x=F[i,:,0]-m
        use=abs(x)<.15
        vals=[]
        def roots(A):
            t=np.array(sorted(A.roots(),key=abs)[:2])
            return np.array([t.mean().real+m,((t[1]-t[0])**2/4).real])
        prev=P.fit(x[use],F[i-1,use,1],12).convert()
        raw=P.fit(x[use],F[i,use,1],12).convert()
        t=np.array(sorted(raw.roots(),key=abs)[:2])
        G=raw-prev
        y=-G(t)/raw.deriv()(t)
        tangent=roots(raw)+[y.mean().real,((t[1]-t[0])*(y[1]-y[0])/2).real]
        vals=[T[i],2*T[i]-T[i-1],2*roots(raw)-roots(prev),roots(raw+G),tangent]
        if i>=2:
            prev2=P.fit(x[use],F[i-2,use,1],12).convert()
            vals.extend([3*T[i]-3*T[i-1]+T[i-2],roots(3*raw-3*prev+prev2)])
            out.append(np.abs(vals-T[i+1]))
            if i==3:print("first real",np.array(vals),T[i+1])
    out=np.array(out)
    print(np.median(out,axis=0),out.max(0))
if __name__=='__main__':rates(times)
