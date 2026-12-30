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
    return np.sort(np.linalg.eigvals(np.linalg.solve(M,G)).real),abs(M[0,1])/np.sqrt(M[0,0].real*M[1,1].real)
def compare(tau):
    mass,M,G=get(tau)
    mid=len(mass)//2
    idx=np.arange(mid-1,mid+2)
    b=mass[mid]
    d=mass[mid+1]-b
    assert np.allclose(mass[idx],[b-d,b,b+d])
    overlap=abs(M[np.ix_(idx,idx)])**2
    L=(1-overlap[0,1])/d**2
    R=(1-overlap[1,2])/d**2
    n=(1-overlap[0,2])/(4*d*d)
    a=np.array([1,-2,1])/d**2
    acc=a@overlap@a
    m,cur,q,p=fit(tau,16,.2)
    # polynomial in displacement from fitted extremum
    t=p.roots()
    t=t[np.argsort(abs(t))[:2]]
    C=m+t.mean().real
    Q=((t[1]-t[0])**2/4).real
    v=p.deriv()(t)
    S=-sum(1/v).real
    g,r=direct(tau)
    target=(1-(r*r if Q>0 else r**-2))/(4*Q)
    def evalg(D):
        det=(v.prod()/(4*Q*D)).real
        return np.sort(np.roots([1,-S*det,det]).real)
    h=n+(C-b)*(R-L)/d
    corrected=h-(Q-d*d)*acc/6
    # F1 tangent at flow extremum
    speed=n+(m-b)*(R-L)/d
    tangent=np.linalg.eigvalsh([[0,cur/np.sqrt(speed)],[cur/np.sqrt(speed),-p.coef[3]/speed]])
    if len(mass)==7:
        i,j=np.triu_indices(len(mass),1)
        A=(mass[i]+mass[j])/2-b
        B=((mass[i]-mass[j])/2)**2
        f=(1-abs(M[i,j])**2)/(4*B)
        X=np.column_stack([np.ones_like(A),A,A*A,B,A**3,A*B,A**4,A*A*B,B*B])
        coef=np.linalg.lstsq(X,f,rcond=None)[0]
        print("fit",coef[3],2*coef[2],acc,coef[3]/acc)
        if tau==reference:
            global rho,cal,scale
            rho=coef[3]/acc
            cal=coef/acc
            scale=acc
    trial=h+(Q-d*d)*rho*acc
    dx=C-b
    def rest(x,y):
        return acc*np.array([0,0,x*x,y,x**3,x*y,x**4,x*x*y,y*y])@cal
    full=h+rest(dx,Q)-rest(0,d*d)-dx*(rest(d/2,d*d/4)-rest(-d/2,d*d/4))/d
    raw=h+(full-h)*scale/acc
    print(tau,acc,n,(target-h)/((Q-d*d)*acc),[max(abs(evalg(w)-g)) for w in [corrected,trial,full,raw]],flush=True)
if __name__=='__main__':
    from functools import lru_cache
    get=lru_cache(None)(get)
    for idx in [4,6,9]:
        reference=times[idx]
        compare(reference)
        for j in [4,6,9,0,1,2]:
            if j!=idx:compare(times[j])
