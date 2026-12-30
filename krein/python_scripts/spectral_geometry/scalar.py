from pathlib import Path
import numpy as np, re
from numpy.polynomial import Polynomial as P
base=Path.home()/'Dropbox (Personal)/research/multigrid/wilson_specflow'
def reference(tau):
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
    return np.array([r.mean().real,((r[1]-r[0])**2/4).real,tr])
def flow(tau):
    f=np.loadtxt(base/'702'/('U_smr_'+tau)/'eval.dat')
    return f[np.unique(f[:,0],return_index=True)[1]][::-1]*[-1,1,-1]
def fit(tau,degree=8,width=.1):
    m,e,slope=flow(tau).T
    i=np.flatnonzero((m>1.25)&(m<1.6)&(slope>=0)&(np.roll(slope,-1)<0))
    assert len(i)==1
    center=m[i[0]]+.003125
    use=abs(m-center)<width
    p=P.fit(m[use]-center,e[use],degree).convert()
    t=min(p.deriv().roots(),key=abs)
    assert abs(t.imag)<1e-10
    m0=center+t.real
    p=p(P([t.real,1]))
    a=-p.coef[2]
    q=p.coef[0]/a
    return m0,a,q,p
def predict(tau,degree=8,width=.1):
    m,a,q,p=fit(tau,degree,width)
    # inverse series of t sqrt(B(t)), B(0)=1
    B=-p.coef[2:]/a
    inv=[0,1]
    for j in range(2,degree):
        power=[1.]
        for k in range(1,j):
            power.append(sum(((-j/2+1)*i-k)*B[i]*power[k-i] for i in range(1,k+1))/k)
        inv.append(power[-1]/j)
    return np.array([[m+sum(inv[2*i]*q**i for i in range(1,k+1)),q*sum(inv[2*i+1]*q**i for i in range(k+1))**2,2/a*sum(i*inv[2*i]*q**(i-1) for i in range(1,k+1))] for k in range(degree//2)])
times=[f'{i/480:.6f}' for i in range(1882,1906)]
def rational(tau,l=4,k=4,width=.15,slopes=True):
    m,e,s=flow(tau).T
    center=fit(tau)[0]
    take=abs(m-center)<width
    t=(m[take]-center)/width
    e=e[take]
    s=s[take]*width
    def design(d):
        B=np.vander(t,d+1,increasing=True)
        return B,np.column_stack([t*0,B[:,:-1]*np.arange(1,d+1)])
    A,Ap=design(l)
    B,Bp=design(k)
    X=np.column_stack([A,-e[:,None]*B[:,1:]])
    Y=np.column_stack([Ap,-s[:,None]*B[:,1:]-e[:,None]*Bp[:,1:]])
    if slopes:
        X=np.vstack([X,Y])
        e=np.r_[e,s]
    fitcoef=np.linalg.lstsq(X,e,rcond=1e-13)[0]
    N=P(fitcoef[:l+1])
    D=P(np.r_[1,fitcoef[l+1:]])
    roots=N.roots()
    z=roots[np.argsort(abs(roots))[:2]]
    return np.array([center+width*z.mean().real,((z[1]-z[0])**2/4).real*width**2,-width*sum(D(z)/N.deriv()(z)).real]),min(abs(D.roots()),default=np.inf)*width
if __name__=='__main__':
    refs=np.array([reference(t) for t in times])
    def stats(est):
        E=abs(np.array(est)-refs)
        print(' '.join('%.3g'%x for x in np.r_[E[:4].max(0),E[4:].max(0),np.median(E,0)]))
    for i in range(4):stats([predict(t)[i] for t in times])
    for j,k in [(16,0),(8,8),(5,5)]:
        for slopes in [False,True]:
            stats([rational(t,j,k,.1 if j==5 else .2,slopes)[0] for t in times])
