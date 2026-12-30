from pathlib import Path
import numpy as np, re
from numpy.polynomial import Polynomial as P
base=Path.home()/'Dropbox (Personal)/research/multigrid/wilson_specflow'
def extract(tau):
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
    return r,M,G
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
def compare(t):
    r,M,G=extract(t)
    c=r.real.mean()
    q=((r[1]-r[0])**2/4).real
    S=np.trace(np.linalg.solve(G,M)).real
    V=np.trace(np.diag(r-c)@np.linalg.solve(G,M)).real
    # pair eigenvector coordinates to orthonormal frame
    X=np.linalg.inv(np.linalg.cholesky(M).conj().T)
    C=X.conj().T@G@X
    N=np.linalg.solve(X,np.diag(r-c)@X)
    m,e,s=flow(t).T
    idx=abs(m-c)<.21
    x=m[idx]-c
    P=x*x-q
    az=1/V
    D=V*V-q*S*S
    results=[-az*P,-P/V,-P*(V-S*x)/D,-P/(V+S*x)]
    vals=[]
    for a in x:
        A=N-a*np.eye(2)
        Y=C@A
        z=np.linalg.eigvalsh((Y+Y.conj().T)/2)
        u=np.linalg.svd(A)[2][-1].conj()
        vals.append([z[np.argmin(abs(z))],np.vdot(u,Y@u).real])
    results.extend(np.array(vals).T)
    return x,e[idx],np.array(results),P,V,S
def score():
    rows=[];extra=[]
    for t in times:
        x,e,p,P,V,S=compare(t)
        ids=[2,3,4,5]
        R=p[ids]
        b=(e-R)/P**2
        l,r=0,len(x)-1
        use=(abs(x)<.15)
        z=(x-x[l])/(x[r]-x[l])
        linear=b[:,l,None]*(1-z)+b[:,r,None]*z
        m,_,s=flow(t).T
        s=s[abs(m-extract(t)[0].real.mean())<.21]
        h=x[r]-x[l]
        Z=z*z*(3-2*z)
        base=e[l]*(1-Z)+e[r]*Z+h*z*(1-z)*((1-z)*s[l]-z*s[r])
        a=R[0]
        D=V*V-S*S*(x[0]**2-P[0])
        da=(-2*x*(V-S*x)+P*S)/D
        db=(s-da-4*x*P*b[0])/P**2
        cubic=a+P**2*(b[0,l]*(1-Z)+b[0,r]*Z+h*z*(1-z)*((1-z)*db[l]-z*db[r]))
        extra.append([max(abs((y-e)[use])) for y in (base,cubic)])
        estimates=[R,R+P**2*b[:,l,None],R+P**2*linear]
        if rows:
            estimates.append(R+P**2*previous)
        else:
            estimates.append(R+P**2*linear)
        previous=linear[:,[np.argmin(abs(x))]]
        rows.append(np.max(abs((np.array(estimates)-e)[:,:,use]),axis=2))
    v=np.array(rows);print(np.median(extra,axis=0),np.max(extra,axis=0),np.sum(np.diff(extra,axis=1)<0))
    for a in (v[1:],v[:4],v[4:]):
        print(np.round(np.median(a,axis=0)*1e6,3))
    print(np.round(v.max(axis=0)*1e6,3))
if __name__=='__main__':score()
