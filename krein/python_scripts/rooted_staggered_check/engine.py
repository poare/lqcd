"""Quartic vertices of the Aubin-Bernard Lagrangian as explicit 4n x 4n matrices.

Units f = 1 (f ~ 131 MeV convention).  Euclidean Lagrangian
  L = (1/8) Tr dSigma dSigma^+ - (mu m/4) Tr(Sigma+Sigma^+) + (2 m0^2/3)(sum_a phi_I,aa)^2 + a^2 (U+U').
Field parametrization family (unitary through 4th order):
  Sigma = 1 + i Phi - Phi^2/2 - i beta Phi^3 + (beta-1/8) Phi^4;  beta=1/6 exponential, beta=1/4 Cayley.
"""
import itertools, numpy as np
s0=np.eye(2);sx=np.array([[0,1],[1,0]]);sy=np.array([[0,-1j],[1j,0]]);sz=np.diag([1,-1])
g=[np.kron(sx,s) for s in (sx,sy,sz)]+[np.kron(sy,s0)]
g5=g[0]@g[1]@g[2]@g[3]
I4=np.eye(4)
TASTE={'P':[g5],'A':[1j*x@g5 for x in g],'T':[1j*g[i]@g[j] for i in range(4) for j in range(i+1,4)],'V':g,'I':[I4]}
for v in TASTE.values():
    for t in v: assert np.allclose(t,t.conj().T) and np.allclose(t@t,I4)
PERMS=list(itertools.permutations(range(4)))

def flavor_basis(n,traceless=False):
    """Hermitian n x n matrices with tr(l_i l_j)=delta_ij; the singlet 1/sqrt(n) comes first."""
    out=[] if traceless else [np.eye(n)/np.sqrt(n)]
    for i in range(n):
        for j in range(i+1,n):
            m=np.zeros((n,n),complex);m[i,j]=m[j,i]=2**-.5;out.append(m)
            m=np.zeros((n,n),complex);m[i,j]=-1j*2**-.5;m[j,i]=1j*2**-.5;out.append(m)
    for k in range(1,n):
        out.append(np.diag([1.]*k+[-k]+[0.]*(n-k-1))/np.sqrt(k*(k+1)))
    return out

class Model:
    def __init__(s,n,mum,C=None,m0sq=0.,beta=1/6,tastes=True):
        s.n,s.mum,s.m0sq=n,mum,m0sq
        s.C=dict(C1=0,C3=0,C4=0,C6=0,C2V=0,C2A=0,C5V=0,C5A=0); s.C.update(C or {})
        s.c=[1,1j,-.5,-1j*beta,beta-1/8]; s.cc=[np.conj(x) for x in s.c]
        up=lambda x:np.kron(x,np.eye(n))
        s.x5=up(g5); s.xv=[up(x) for x in g]; s.xa=[up(x@g5) for x in g]; s.xab=[up(g5@x) for x in g]
        s.xt=[(up(g[i]@g[j]),up(g[j]@g[i])) for i in range(4) for j in range(i+1,4)]
    def _single(s):
        C=s.C  # list of (coef in +a^2V, xi_left, xi_right, second factor daggered)
        L=[(-C['C1'],s.x5,s.x5,True)]
        L+=[(-C['C3'],x,x,False) for x in s.xv]
        L+=[(-C['C4'],a,b,False) for a,b in zip(s.xa,s.xab)]
        L+=[(-C['C6'],a,b,True) for a,b in s.xt]
        return [t for t in L if t[0]!=0]
    def _double(s):
        C=s.C
        L=[(-C['C2V']/2,x,x,False) for x in s.xv]+[(-C['C2A']/2,a,b,False) for a,b in zip(s.xa,s.xab)]
        L+=[(-C['C5V']/2,x,x,True) for x in s.xv]+[(-C['C5A']/2,a,b,True) for a,b in zip(s.xa,s.xab)]
        return [t for t in L if t[0]!=0]
    # the "+h.c." terms: (1/2)(X + X^*) -> Re X, taken at the end on Hermitian-symmetric sums.
    def multilinear(s,X,pdot,parts=('kin','mass','pot')):
        """Sum over all assignments of the N legs X[...] (batched, shape (N,batch,d,d) for N=2 or 4).
        pdot(first,second): Euclidean dot product of the total momenta (all incoming) of two leg groups."""
        N=len(X); d=X[0].shape[-1]; tot=0
        tr=lambda A:np.trace(A,axis1=-2,axis2=-1)
        for perm in itertools.permutations(range(N)):
            Y=[X[k] for k in perm]
            pre=[np.eye(d)]
            for y in Y: pre.append(pre[-1]@y)
            suf=[np.eye(d)]
            for y in reversed(Y): suf.append(y@suf[-1])
            suf=suf[::-1]
            if 'kin' in parts:
                for j in range(1,N):
                    # d(Phi^j) d(Phi^k) -> (i P_j)(i P_k) = -P_j.P_k
                    tot=tot+(1/8)*s.c[j]*s.cc[N-j]*(-pdot(perm[:j],perm[j:]))*tr(pre[N])
            if 'mass' in parts: tot=tot-(s.mum/4)*2*np.real(s.c[N])*tr(pre[N])
            if 'pot' in parts:
                for co,a,b,dag in s._single():
                    for j in range(N+1):
                        z=s.c[j]*(s.cc if dag else s.c)[N-j]
                        tot=tot+co*z*tr(a@pre[j]@b@suf[j])
                for co,a,b,dag in s._double():
                    for j in range(N+1):
                        z=s.c[j]*(s.cc if dag else s.c)[N-j]
                        tot=tot+co*z*tr(a@pre[j])*tr(b@suf[j])
            if 'pot' in parts and N==4 and s.m0sq:
                # the m0 term is (2 m0^2/3)(Tr[-i log Sigma]/4)^2 and -i log Sigma = Phi+(1/6-beta)Phi^3+...
                b=np.real(-s.c[3]/1j)
                tot=tot+(4*s.m0sq/3)/16*(1/6-b)*tr(Y[0])*tr(Y[1]@Y[2]@Y[3])
        return np.real(tot)
    def mass2(s,e):
        """tree mass^2 of the normalized field direction e (4n x 4n), including hairpins"""
        v=s.multilinear([e[None],e[None]],lambda a,b:0.)[0]
        # singlet: (2 m0^2/3)(sum_a phi_aa)^2, with phi_aa = Tr(e)/4
        return v+(4*s.m0sq/3)*np.real(np.trace(e)/4)**2
