from scalar import flow,base
import numpy as np
from numpy.polynomial import Polynomial as P
from itertools import permutations
events=[('3.270833',.88,.88),('3.272917',.88,0),('3.277083',.88,0),('3.279167',.88,0),('3.487500',1.86,1.8),('3.493750',1.86,1.87)]+[(f'{i/480:.6f}',1.4,1.4 if i<1885 else 0) for i in range(1882,1887)]
def inputs(t,b,shift):
    prefix='EvalNormSmall/702_' if shift else ('EvalImNormSmall/702_' if b==1.4 else 'EvalImNormSmall/')
    path=base/'702_3'/(prefix+'U_smr_'+t)/'eval_cmplx.final'
    v=np.loadtxt(path)
    v=v[:,0]+shift+1j*v[:,1]
    r=v[np.argsort(abs(v-b))[:2]]
    if t=='3.487500': r=np.r_[r[0],r[0].conjugate()] # second inferred by symmetry
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat',usecols=(0,1,2))
    m,e,s=(f[np.unique(f[:,0],return_index=True)[1]][::-1]*[-1,1,-1]).T
    j=np.flatnonzero(s[:-1]*s[1:]<0)
    k=min(j,key=lambda i:abs((m[i]+m[i+1])/2-b))
    i=min([k,k+1],key=lambda l:abs(s[l]))
    return m,e,s,i,r
def design(inp,n,levels=3):
    m,e,s,i,r=inp
    idx=i+n*np.arange(-(levels//2),levels//2+1)
    d=m[i+n]-m[i]
    x=(m[idx]-m[i])/d
    V=np.vander(x,2*levels,increasing=True)
    B=np.linalg.inv(np.vstack([V,np.column_stack([x*0,V[:,:-1]*np.arange(1,2*levels)])]))
    p=P(B@np.r_[e[idx],d*s[idx]])
    z=p.roots()
    q=-4*d*e[i]/(s[i+n]-s[i-n])
    target=np.sqrt(complex(q))*np.array([1,-1])
    pair=lambda z:z[list(min(permutations(range(len(z)),2),key=lambda j:max(abs(d*z[list(j)]-target))))]
    y=pair(z)
    error=lambda a:min(max(abs(a*d+m[i]-r)),max(abs(a*d+m[i]-r[::-1])))
    sens=np.abs((np.vander(y,levels*2,increasing=True)@B)*d/p.deriv()(y)[:,None])
    rng=np.random.default_rng(572)
    errors=[]
    for k in range(128):
        z1=P(p.coef+B@np.r_[rng.uniform(-1,1,levels)*1e-11,d*rng.uniform(-1,1,levels)*1e-9]).roots()
        errors.append(error(pair(z1)))
    return d,error(y),float(np.median(errors)),float(np.max(errors)),sens[:,:levels].sum(1).max(),sens[:,levels:].sum(1).max()*d
for j in [0,4,5,6,9,10]:
    print(events[j],np.array([design(inputs(*events[j]),k) for k in [1,2,4,8]]))
for event in events:
    m,e,s,i,r=inputs(*event)
    f=np.loadtxt(base/'702'/('U_smr_'+event[0])/'eval.dat',usecols=(0,1,2))
    E=f[f[:,0]==-m[i],1]
    print(event[0],min(abs(E[1:]-e[i]))/2,max(abs(r-m[i])))
