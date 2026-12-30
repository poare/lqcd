from scalar import base,flow,fit,times
import numpy as np
def field(path):
    with path.open('rb') as f:
        while True:
            b=f.read(144)
            assert b[:4]==bytes.fromhex('456789ab')
            n=int.from_bytes(b[8:16],'big')
            key=b[16:].split(b'\0')[0]
            if key==b'ildg-binary-data':
                assert n==32**3*32*12*16
                return np.memmap(path,dtype='>c16',mode='r',offset=f.tell(),shape=(n//192,12))
            if key in (b'grid-format',b'scidac-private-record-xml'):
                info=f.read(n)
                if key==b'grid-format':assert b'BIG' in info
                else:assert b'<precision>D</precision>' in info
                f.seek((-n)%8,1)
            else:f.seek(n+(-n)%8,1)
def grams(files):
    X=list(map(field,files))
    m=len(X)
    g=np.zeros((2,m,m),complex)
    for i in range(0,len(X[0]),8192):
        a=np.array([v[i:i+8192] for v in X],complex)
        for j,b in enumerate([a[:,:,:6],a[:,:,6:]]):
            z=b.reshape(m,-1)
            g[j]+=z.conj()@z.T
    M=g.sum(0)
    G=g[0]-g[1]
    r=np.sqrt(M.diagonal().real)
    return M/np.outer(r,r),G/np.outer(r,r)
def get(tau):
    path=base/'702'/('U_smr_'+tau)
    files=sorted(path.glob('evecfield_*_0'))
    mass=np.array([-float(v.name.split('_')[1]) for v in files])
    M,G=grams(files)
    m,e,s=flow(tau).T
    err=max(abs(G.diagonal()+np.interp(mass,m,s)))
    assert err<1e-9,err
    return mass,M,G
from pathlib import Path
import numpy as np, re
from numpy.polynomial import Polynomial as P
base=Path.home()/'Dropbox (Personal)/research/multigrid/wilson_specflow'
def direct(tau):
    shifted=float(tau)<3.927
    folder=base/'702_3'/('EvalNormSmall' if shifted else 'EvalImNormSmall')/(('' if tau=='3.950000' else '702_')+'U_smr_'+tau)
    tag=('-1.870000' if tau=='3.922917' else '-1.400000') if shifted else '0.000000'
    ev=np.loadtxt(folder/'eval_cmplx.final')
    ev=ev[:,0]+1j*ev[:,1]+1.4*shifted
    i=np.flatnonzero((ev.real>1)&(ev.real<2))
    i=i[np.argsort(abs(ev[i].imag))[:2]]
    r=ev[i]
    assert abs(r.sum().imag)<1e-6 and abs((np.diff(r)[0]**2).imag)<1e-6
    path=folder/f'evec_{tag}_overlaps.xml'
    tr=np.nan
    if path.exists():
        txt=path.read_text()
        def gram(key):
            block=txt.split('<'+key+'>')[1].split('</'+key+'>')[0]
            a=np.array(re.findall('<elem>([^<]+)</elem>',block),float).view(complex)
            return a.reshape(round(np.sqrt(a.size)),-1)[np.ix_(i,i)]
        M,G=gram('Mdata'),gram('Gdata')
        assert np.max(abs((r[:,None].conj()-r)*G))<1e-6
        tr=np.trace(np.linalg.solve(G,M)).real
    return r,np.sort(np.linalg.eigvals(np.linalg.solve(M,G)).real)
def sample(t):
    mass,M,G=get(t)
    m,e,s=flow(t).T
    r,g=direct(t)
    j=len(mass)//2
    sl=slice(j-1,j+2)
    return mass[sl],np.interp(mass[sl],m,e),-np.interp(mass[sl],m,s),M[sl,sl].copy(),G[sl,sl].copy(),r,g
frames=times[:3]+[times[j] for j in [4,6,9]]
def compare(row):
    m,e,chi,M,G,r,g=map(np.array,row)
    J=np.diag(chi).astype(complex)
    for i in range(len(m)):
        for j in range(i):
            J[i,j]=-(e[i]-e[j])/(m[i]-m[j])*M[i,j]
            J[j,i]=J[i,j].conjugate()
    print('gram',np.max(abs(J-G)))
    b=m[1]
    for name,idx,Y in [('two',[0,2],J),('ordinary',[0,1,2],G),('metric',[0,1,2],G),('recover',[0,1,2],J),('abs',[0,1,2],abs(M)*np.real(J/M))]:
        ix=np.ix_(idx,idx)
        N=(abs(M) if name=='abs' else M)[ix]
        W=Y[ix]
        U,V=(N,W) if name=='ordinary' else (W,N)
        A=U*(m[idx]-b)+V*e[idx]
        z,R=np.linalg.eig(np.linalg.solve(U,A))
        q=-e[1]*(m[2]-m[0])*2/(-chi[2]+chi[0])
        from itertools import permutations
        target=np.sqrt(complex(q))*np.array([1,-1])
        i=list(min(permutations(range(len(z)),2),key=lambda pair:max(abs(z[list(pair)]-target))))
        z=z[i]+b
        R=R[:,i]
        E=np.sort(np.linalg.eigvals(np.linalg.solve(R.conj().T@N@R,R.conj().T@W@R)).real)
        print(name,*['%.3g'%x for x in [min(max(abs(z-r)),max(abs(z-r[::-1]))),max(abs(E-g)),np.linalg.cond(U)]])
def herm(row):
    from numpy.polynomial import Polynomial as P
    from itertools import permutations
    m,e,chi,M,G,r,g=map(np.array,row)
    d=m[2]-m[1]
    v=(m-m[1])/d
    for idx in [[0,2],[0,1,2]]:
        n=len(idx)*2
        A=np.vander(v[idx],n,increasing=True)
        Ap=np.column_stack([v[idx]*0,A[:,:-1]*np.arange(1,n)])
        p=P(np.linalg.solve(np.vstack([A,Ap]),np.r_[e[idx],-d*chi[idx]]))
        z=p.roots()*d
        q=4*d*e[1]/(chi[2]-chi[0])
        target=np.sqrt(complex(q))*np.array([1,-1])
        i=list(min(permutations(range(len(z)),2),key=lambda pair:max(abs(z[list(pair)]-target))))
        z=z[i]+m[1]
        print(n-1,min(max(abs(z-r)),max(abs(z-r[::-1]))))
if __name__=='__main__':
    for t in frames:
        row=sample(t)
        print(t)
        compare(row)
        herm(row)
