from snapshots import sample,frames,base,flow
import numpy as np
def witness(row,t,tol=0):
    m,e,chi,M,G,r,g=map(np.array,row)
    b=m[1]
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    E=f[f[:,0]==-b,1]
    gap=min(abs(E[1:]))-.06
    assert gap>0
    y=m-b
    A=G*y+M*e
    A=(A+A.conj().T)/2
    B=(np.outer(y,y)+np.outer(e,e))*M+(np.outer(y,e)+np.outer(e,y))*G
    Z=(y[:,None]+y)*M+(e[:,None]+e)*G
    # whiten for witness selection
    lam,U=np.linalg.eigh(M)
    W=U/np.sqrt(lam)
    def checkinterval(l,h):
        x=(l+h)/2-b
        rad=(h-l)/2
        gap=min(abs(E[1:]))-abs(x)-rad
        T=A-x*G
        S=B-x*Z+x*x*M
        d,V=np.linalg.eigh(W.conj().T@S@W)
        v=W@V[:,0]
        ch=np.vdot(v,G@v).real/np.vdot(v,M@v).real
        print('gap, residual, chirality, uncertainty',gap,np.sqrt(d[0]),ch,2*(np.sqrt(d[0])+rad+tol*np.linalg.norm(v,1)/np.sqrt(np.vdot(v,M@v).real))/gap)
    def cover(l,h,sign):
        todo=[(l-b,h-b,0)]
        count=0
        worst=-np.inf
        while todo:
            x1,x2,n=todo.pop()
            z=(x1+x2)/2
            gap=min(abs(E[1:]))-max(abs(x1),abs(x2))
            def form(x):return B-x*Z+x*x*M-sign*gap*(A-x*G)
            d,V=np.linalg.eigh(W.conj().T@form(z)@W)
            v=W@V[:,0]
            upper=max(np.vdot(v,form(x)@v).real for x in [x1,x2])/np.vdot(v,M@v).real
            delta=tol*np.linalg.norm(v,1)/np.sqrt(np.vdot(v,M@v).real)
            hnorm=max(np.sqrt(max(0,np.vdot(v,(B-x*Z+x*x*M)@v).real/np.vdot(v,M@v).real)) for x in [x1,x2])
            upper+=delta*(2*hnorm+delta+gap)
            if upper<-1e-11:
                count+=1
                worst=max(worst,upper)
            elif n<22:
                todo.extend([(x1,z,n+1),(z,x2,n+1)])
            else:
                print('fail',x1+b,x2+b,upper)
                return
        print(t,sign,count,worst)
    from numpy.polynomial import Polynomial as P
    xs=m-b
    V=np.vander(xs,6,increasing=True)
    P1=np.column_stack([xs*0,V[:,:-1]*np.arange(1,6)])
    z=P(np.linalg.solve(np.vstack([V,P1]),np.r_[e,-chi])).roots()
    selected=z[(abs(z)<.06)&(abs(z.imag)<1e-10)]
    if len(selected)==2:
        left,right=sorted(selected.real+b)
        a,c,d,h=left-.00007,left+.00007,right-.00007,right+.00007
        print(a,c,d,h)
        cover(b-.06,a,-int(np.sign(e[1])))
        cover(c,d,int(np.sign(e[1])))
        cover(h,b+.06,-int(np.sign(e[1])))
        checkinterval(a,c)
        checkinterval(d,h)
    else:
        cover(b-.06,b+.06,int(np.sign(e[1])))
def logged(t):
    path=base/'702'/('U_smr_'+t)
    mass=sorted(-float(v.name.split('_')[1]) for v in path.glob('evecfield_*_0'))
    m,e,s=flow(t).T
    logs='\n'.join(p.read_text(errors='replace') for p in path.glob('specflow.pbs.o*'))
    import re
    vals={}
    for E,R in re.findall(r'\[\s*0\] eval =\s*(\S+).*?evalMaxApprox\^2\s*(\S+).*?conv 1',logs):
        vals[float(E)]=float(R)
    i=len(mass)//2
    print(t,[vals.get(float(a)) for a in np.interp(mass[i-1:i+2],m,e)])
if __name__=='__main__':
    for t in frames:
        logged(t)
        witness(sample(t),t,1e-9)
