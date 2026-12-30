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
    # precompute witnesses
    def run(width,step,d,endpoint=False):
        nodes=np.linspace(-width,width,round(2*width/step)+1)
        mids=(nodes[1:]+nodes[:-1])/2
        window=f[(abs(f[:,0]+b)<width+.007)]
        samples=np.unique(-window[:,0])
        gaps=np.array([np.sort(abs(window[window[:,0]==-a,1]))[1] for a in samples])
        T=np.linalg.svd(U[:,2:],full_matrices=False)
        L=T[0][:,:5]
        R=T[2][:5].conj().T/T[1][:5]
        def bound(j):
            z=mids[j]
            gap=max(gaps-abs(samples-b-z))-step/2-w*d-.0001
            H0=(H-z*V[:,2:])@R
            A=L.conj().T@H0
            val,Y=np.linalg.eigh((A+A.conj().T)/2+H0.conj().T@H0/gap)
            p=Y[:,0]
            v=L@p
            res=1e-8*norm(R@p,1)
            def diff(u):return np.sqrt(max(0,2-2*abs(np.vdot(u,v))))
            lv=min([l[i]+w*diff(U[:,i]) for i in [0,1]]+[l[2]+w*diff(q)])
            if endpoint:
                slope=min(maxgrad+(lv+l[2])*diff(q),.116+(lv+l[1])*diff(U[:,1]),.106+(lv+l[0])*diff(U[:,0]))
            else:
                slope=-mingrad+(lv+l[2])*diff(q)
            def one(x):
                y=(H-x*V[:,2:])@(R@p)
                return np.vdot(v,y).real+res+d*slope+d*d/6+(norm(y)+res+d*lv)**2/gap
            return max(one(nodes[j]),one(nodes[j+1])),z,gap,res
        if endpoint:return max(bound(0),bound(len(mids)-1))
        return max(bound(j) for j in range(len(mids)))
    for d in [.00125,.0018]:
        print(d,e-1e-8-maxgrad*d-d*d/6-(e+1e-8+l[2]*d)**2/(.1051-w*d),run(.08125,.00025,d,True),run(.08125,.00025,d))
if __name__=='__main__':calc()
