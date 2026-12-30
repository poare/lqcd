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

    return files,ev[i]
from scalar import fit
def sample(t):
    paths=sorted((base/'702'/('U_smr_'+t)).glob('evecfield_*_0'))
    return paths,np.array([-float(p.name.split('_')[1]) for p in paths])

def kernels(U,V,ev):
    G=U.conj().T@V
    N=np.diag(ev-ev.mean())
    B=U@np.linalg.inv(G)@U.conj().T/2
    A=U@N@np.linalg.inv(G)@U.conj().T
    return (A+A.conj().T)/2,(B+B.conj().T)/2
def check(t):
    paths,m=sample(t)
    if len(m)==7:paths,m=paths[2:5],m[2:5]
    files,ev=pair(t)
    U,V=stable(files+paths)
    A,B=kernels(U[:,:2],V[:,:2],ev)
    m0,a,q,p=fit(t,12,.15)
    k=p.coef[3]/(2*a)
    l=5*p.coef[3]**2/(8*a*a)+p.coef[4]/(2*a)
    P=np.array([np.outer(v,v.conj()) for v in U[:,2:].T])
    P0,P1,P2=np.einsum('ij,jkl->ikl',np.linalg.inv(np.vander(m-m0,3,increasing=True)),P)
    def err(A,est):return np.linalg.norm(A-est,ord='nuc')/np.linalg.norm(A,ord='nuc')
    C=P0+q*(P2+3*k*P1)
    m2,_,_,Pfit=fit(t,16,.2)
    offsets=sorted(Pfit.roots(),key=abs)[:2]
    D=np.array([P0+(z+m2-m0)*P1+(z+m2-m0)**2*P2 for z in offsets])
    Z=-D/Pfit.deriv()(np.array(offsets))[:,None,None]
    AA=(Z[1]-Z[0])*(offsets[1]-offsets[0])/2
    BB=Z.mean(0)
    print(t,"full",err(A,AA),err(B,BB),np.linalg.eigvalsh(AA)[[0,-1]],"base",np.round([np.trace(A).real,1/a,(1+4*l*q)/a,np.linalg.eigvalsh(A)[0],err(A,P0/a),err(A,C*(1+4*l*q)/a),err(A/np.trace(A),P0),err(A/np.trace(A),C),err(B,(P1+2*k*P0)/(2*a))],7),flush=True)
if __name__=='__main__':
    for i in [0,1,2,4,6,9]:check(times[i])
