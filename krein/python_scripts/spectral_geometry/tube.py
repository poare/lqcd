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

from overlap import field
from scalar import base,times
import numpy as np
def modes(t):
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

    return files,ev[i]
from scalar import fit
def sample(t):
    paths=sorted((base/'702'/('U_smr_'+t)).glob('evecfield_*_0'))
    return paths,np.array([-float(p.name.split('_')[1]) for p in paths])


def read(t):
    paths,m=sample(t)
    j=len(paths)//2
    files,ev=modes(t)
    files=files+[paths[j]]
    U,V=stable(files)
    X=list(map(field,files))
    peaks=np.zeros(3)
    ipr=np.zeros(3)
    total=np.zeros(3)
    for i in range(0,len(X[0]),4096):
        a=np.array([v[i:i+4096] for v in X],complex)
        p=(abs(a)**2).sum(axis=2)
        peaks=np.maximum(peaks,p.max(1));ipr+=(p*p).sum(1);total+=p.sum(1)
    peaks/=total
    ipr/=total**2
    dist=np.sqrt(2-2*abs(U[:,:2].conj().T@U[:,2]))
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    h=f[f[:,0]==-m[j],1][:2]
    print(m[j],ev,peaks,ipr,dist,h)
    print(np.sqrt(8/3)*(np.sqrt(peaks[:2])+np.sqrt(peaks[2]))*dist)
    return peaks,ipr,dist,h

def calc():
    t='3.929167'
    peaks,ipr,dist,h=read(t)
    paths,m=sample(t)
    files,ev=modes(t)
    U,V=stable(files+paths)
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    E=np.array([f[f[:,0]==-x,1][0] for x in m])
    b=m[3]
    e=E[3]
    H=V[:,2:]*(m-b)+U[:,2:]*E
    q=U[:,5]
    norm=np.linalg.norm
    l=np.sqrt(8*peaks/3)
    w=2/np.sqrt(3)
    maxgrad=min(np.array([.106,.116])+(l[:2]+l[2])*dist)
    mingrad=max(np.array([.104,.114])-(l[:2]+l[2])*dist)
    twins=U[:,:2].copy()
    twins*=np.exp(-1j*np.angle(q.conj().T@twins))
    mid=twins.mean(1)
    sep=norm(twins[:,0]-twins[:,1])
    err=(l[2]+l[:2].mean())*norm(mid-q)+w*sep**2/4
    maxgrad=min(maxgrad,.111+err)
    mingrad=max(mingrad,np.sqrt((.104**2+.114**2)/2-((l[0]+l[1])*sep/2)**2)-err)
    print(sep,norm(mid-q),err)
    print("gradient interval",mingrad,maxgrad)
    d=.0018
    r=.09
    tau=1e-8
    for ids in [[0,1,3,5,6],[0,2,3,4,6],[0,2,4,6]]:
        X=U[:,2:][:,ids];Y=V[:,2:][:,ids];K=H[:,ids]
        degree=len(ids)-1
        C=np.linalg.inv(np.vander((m[ids]-b)/r,degree+1,increasing=True)).T/(q.conj()@X)[:,None]
        P=X@C
        residual=np.c_[K@C,np.zeros(len(q))]-r*np.c_[np.zeros(len(q)),Y@C]
        M=P.conj().T@residual
        coeff=np.array([sum(M[i,j] for i,j in np.ndindex(M.shape) if i+j==p) for p in range(2*degree+2)]).real
        lower=2*abs(coeff[2])-sum(abs(coeff))
        err=tau*abs(C).sum()
        dev=norm(P[:,1:],axis=0).sum()
        def rem(arr):return norm(arr-q[:,None]*(q.conj()@arr),axis=0).sum()
        rho=rem(residual)+err+d*(l[2]+w*dev)
        pert=d*maxgrad+d*d/6+2*d*l[2]*dev+w*d*dev**2+err*(1+dev)
        cost=pert+rho**2/(.1051-r-w*d)
        def real_bound(low,high):
            s=high
            dev1=norm(P[:,1:],axis=0)@s**np.arange(1,len(ids))
            rem1=norm(residual-q[:,None]*(q.conj()@residual),axis=0)@s**np.arange(len(ids)+1)
            eps1=tau*abs(C).sum(0)@s**np.arange(len(ids))
            rho1=rem1+eps1+d*(l[2]+w*dev1)
            last=-d*mingrad+d*d/6+2*d*l[2]*dev1+w*d*dev1**2+eps1*(1+dev1)+rho1**2/(.1051-r*s-w*d)
            poly=coeff[0]+abs(coeff[1])*s+coeff[2]*low**2+abs(coeff[3:])@s**np.arange(3,len(coeff))
            return poly+last
        for steps in [32,128,1024]:
            print(steps,max(real_bound(j/steps,(j+1)/steps) for j in range(steps)))
        if ids==[0,1,3,5,6]:
            for d in [.00125,.0018]:
                print("outer",d,max(real_bound(j/128,(j+1)/128) for j in range(64,128)))
            X=.5*dev+rho/(.1051-r/2-w*d)
            print("slope",X,-mingrad+2*l[2]*X+w*X**2+d*(1+X)**2/3)
            dl=.00125
            print("center",e-tau-dl*maxgrad-dl**2/6-(tau+dl*l[2])**2/(.1051-w*dl))
        print(ids,np.round([lower,err,dev,rem(residual),rho,pert,cost,lower-cost],10),coeff[:5])
if __name__=='__main__':calc()
