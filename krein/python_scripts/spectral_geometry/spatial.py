from overlap import field
from scalar import base,times
import numpy as np
def pair(t):
    if float(t)>=3.5:
        shifted=float(t)<3.927
        folder=base/'702_3'/('EvalNormSmall' if shifted else 'EvalImNormSmall')/(('' if t=='3.950000' else '702_')+'U_smr_'+t)
        tag=('-1.870000' if t=='3.922917' else '-1.400000') if shifted else '0.000000'
        ev=np.loadtxt(folder/'eval_cmplx.final')
        ev=ev[:,0]+1j*ev[:,1]+1.4*shifted
        i=np.flatnonzero((ev.real>1)&(ev.real<2))
        i=i[np.argsort(abs(ev[i].imag))[:2]]
        i=i[np.argsort(ev[i].imag if shifted else ev[i].real)]
    else:
        shifted=t in ['3.270833','3.087500','3.100000']
        first=t=='3.270833'
        folder=base/'702_3'/('EvalNormSmall/702_' if first else 'EvalImNormSmall/') 
        folder=folder.parent/(folder.name+'U_smr_'+t) if first else folder/('U_smr_'+t)
        tag='-0.880000' if first else '0.000000'
        ev=np.loadtxt(folder/'eval_cmplx.final')
        ev=ev[:,0]+1j*ev[:,1]+.88*first
        i=[0,1] if first else ([3,1] if t=='3.300000' else [3,4])
    files=[folder/f'evecfield_{tag}_{j}' for j in i]
    if not all(f.exists() for f in files):return
    F=list(map(field,files))
    def chunks():
        for k in range(0,len(F[0]),32768):
            yield np.array([f[k:k+32768] for f in F],complex)
    M=sum(a.reshape(2,-1).conj()@a.reshape(2,-1).T for a in chunks())
    scale=1/np.sqrt(M.diagonal().real).astype(complex)
    scale[1]*=np.exp(-1j*np.angle(M[0,1]))
    r=abs(M[0,1]*scale.prod())
    A=np.sqrt((1+r)/2)
    B=np.sqrt((1-r)/2)
    rot=1j if shifted else 1.
    J=sum((a[:,:,:6].reshape(2,-1).conj()@a[:,:,:6].reshape(2,-1).T-a[:,:,6:].reshape(2,-1).conj()@a[:,:,6:].reshape(2,-1).T) for a in chunks())
    C=scale[:,None]*np.array([[1/(2*A),-1/(2*B*rot)],[1/(2*A),1/(2*B*rot)]])
    Q=C.conj().T@J@C
    gamma=np.array([1,-1])*Q[0,1]/(1+np.array([1,-1])*Q[0,0])
    forced=(abs(Q[0,1])**2/(1-Q[0,0]**2)).real
    stats=[]
    maps=[]
    for Y in chunks():
        l,h=Y*scale[:,None,None]
        u=(l+h)/(2*A)
        v=(h-l)/(2*B*rot)
        def reduce(z):return z.reshape(-1,2,6).sum(axis=2)
        p=reduce(abs(u)**2)
        z=reduce(u.conj()*v)
        w=reduce(abs(v)**2)
        def score(p,z,w):
            a=A*A*p+B*B*w
            H=2*A*B*(rot*z).real
            return [(z.real**2/p).sum(),(z.imag**2/p).sum(),(z.real*z.imag/p).sum(),(((np.sqrt(a+H)-np.sqrt(a-H))/(2*B))**2).sum()]
        z0=(z-p*gamma).sum(1)
        stats.append(score(p.sum(1),z.sum(1),w.sum(1))+score(p,z,w)+[np.sum(z[:,0]-z[:,1]).real,np.sum(z[:,0]-z[:,1]).imag,(z0.real**2/p.sum(1)).sum(),(z0.imag**2/p.sum(1)).sum()])
        pc=p.sum(1)
        zc=z.sum(1)
        ac=A*A*pc+B*B*w.sum(1)
        hc=2*A*B*(rot*zc).real
        maps.append(np.column_stack([zc/np.sqrt(pc),zc,(np.sqrt(ac+hc)-np.sqrt(ac-hc))/(2*B)]))
    return forced,r,((ev[i[1]]-ev[i[0]])**2/4).real,np.sum(stats,axis=0),np.concatenate(maps)
if __name__=='__main__':
    for seq in [['3.270833','3.300000'],['3.925000','3.929167'],['3.087500','3.075000']]:
        for t in seq:
            forced,r,q,s,z=pair(t)
            print(t,forced,r,q,np.round(s,6))
            if t==seq[0]:last=z
            else:
                def cos(a,b):return a@b/np.linalg.norm(a)/np.linalg.norm(b)
                for j in [0,1]:
                    print(j,[cos(a,b) for a in (last[:,j].real,last[:,j].imag) for b in (z[:,j].real,z[:,j].imag)])
                target=z[:,2].real
                for est in [last[:,0].real,last[:,2].real]:
                    print('finite transfer',cos(est,target),np.linalg.norm(est-target)/np.linalg.norm(target))
def ev2():
    def data(t):
        _,r,q,s,z=pair(t)
        return q,np.sqrt((1-r)/((1+r)*abs(q))),z[:,1].copy(),z[:,0].copy()
    old=data(times[1])
    current=data(times[2])
    for j in [4,5,6,7,8,9]:
        q,B,z,a=data(times[j])
        ratio=(j-2)
        def err(x,y):return np.linalg.norm(x-y)/np.linalg.norm(y)
        pred=[c+ratio*(c-o) for o,c in zip(old,current)]
        q0,b0,z0,a0=pred
        f=lambda x,b:4*b*np.sqrt(x)/(1+x*b*b)
        print(times[j],q0,q,err(current[2].real,z.real),err(z0.real,z.real),err(current[3].real,a.real),err(a0.real,a.real),err(f(q0,b0)*z0.real,f(q,B)*z.real))
ev2()
