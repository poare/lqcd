"""All-taste check of part C: zero-momentum two-meson states of every taste, SO(4)-taste and flavor singlet.

States |1_B>=sum_{t in B} tr(a+_t a+_t)|0>, |2_B>=sum_t (tr a+_t)^2|0>, B=P,A,T,V,I; for I the anomaly removes tr phi_I,
leaving |1_I>-|2_I>/n.  First-order vertices between them come from the full quartic Lagrangian (kinetic+mass+taste potential).
Matrix elements are polynomials in n of degree <=3 (flavor factors), checked against engine.py at n=2, continued to n=1/2.
Energies off the P threshold are not degenerate, so vertices off shell depend on the parametrization beta; its spread is an error estimate.
Units f=1 inside, f=sqrt2 F=130.4 MeV.  Hairpins a^2 delta'_V, a^2 delta'_A are inputs (unknown in 1212.4768): scanned.
"""
import sys, numpy as np, itertools
from engine import *
from numerics import split,tab,F,M,hc,eps,S16,fv
f=np.sqrt(2)*F; B5=['P','A','T','V','I']
def couplings(D):  # Delta/f^2 = 16 (...) C ; solve for C1,C3,C4,C6 (f=1)
    A=16*np.array([[1,3,1,3],[0,2,2,4],[1,1,3,3],[0,4,4,0]],float)
    x=np.linalg.solve(A,np.array([D['A'],D['T'],D['V'],D['I']])/f**2)
    return dict(zip(('C1','C3','C4','C6'),x))
def raw(n,C,mum,mB,beta):
    """<psi'|H|psi> L^3 in the 10-state basis at integer n (vertex part)"""
    mod=Model(n,mum,C,beta=beta); lam=np.array(flavor_basis(n)); N=len(lam); H=np.zeros((10,10))
    ij=np.array(list(itertools.product(range(N),repeat=2)))
    for a,Ba in enumerate(B5):
        for b,Bb in enumerate(B5):
            ma,mb=mB[Ba],mB[Bb]; p0=[-1j*ma,-1j*ma,1j*mb,1j*mb]
            pd=lambda x,y:np.real(sum(p0[i] for i in x)*sum(p0[i] for i in y))
            Bt=np.array([np.kron(t,l) for t in [TASTE[Ba][0]] for l in lam])
            v=0;s1=np.kron(I4,np.eye(n))
            def el(X):  return mod.multilinear(X,pd).sum()*len(TASTE[Ba])/(4*ma*mb)
            e2=[np.array([np.kron(t,l) for t in TASTE[Bb] for l in lam])]
            nb=len(e2[0]); one_a=np.kron(TASTE[Ba][0],np.eye(n))[None]; one_b=np.array([np.kron(t,np.eye(n)) for t in TASTE[Bb]])
            I=np.repeat(np.arange(N),nb); J=np.tile(np.arange(nb),N)
            H[2*a,2*b]=el([Bt[I],Bt[I],e2[0][J],e2[0][J]])
            k=len(one_b)
            H[2*a,2*b+1]=el([Bt[np.repeat(np.arange(N),k)]]*2+[one_b[np.tile(np.arange(k),N)]]*2)
            H[2*a+1,2*b]=el([np.repeat(one_a,nb,0)]*2+[e2[0]]*2)
            H[2*a+1,2*b+1]=el([np.repeat(one_a,k,0)]*2+[one_b]*2)
    return H
from functools import lru_cache
PAT=[p for p in itertools.product((0,1),repeat=4) if sum(p)==2]   # position -> which pair; each stands for 4 permutations
@lru_cache(None)
def flav(pat,cut,sa,sb):
    """flavor factor as polynomial in n (np.polyfit order): pairs contracted with sum_i l_i l_i (state 1) or 1 x 1 (state 2);
    cut=None: one trace over 4 legs; cut=j: trace of the first j legs times trace of the rest"""
    v=[]
    for n in (1,2,3,4):
        l=np.array(flavor_basis(n)); one=np.eye(n)[None]; A=l if sa==1 else one; B=l if sb==1 else one
        i,j=[x.ravel() for x in np.meshgrid(range(len(A)),range(len(B)),indexing='ij')]
        X=[A[i] if q==0 else B[j] for q in pat]
        def t(Y):
            m=np.eye(n)[None]
            for y in Y: m=m@y
            return np.trace(m,axis1=-2,axis2=-1)
        v.append(np.real(np.sum(t(X) if cut is None else t(X[:cut])*t(X[cut:]))))
    return np.polyfit([1,2,3,4],v,3)
def rawpoly(C,mum,mB,beta):
    """same matrix as raw(), as polynomial coefficients in n; taste traces 4x4, flavor factors separate"""
    m=Model(1,mum,C,beta=beta); c,cc=m.c,m.cc; sing,doub=m._single(),m._double(); out=np.zeros((4,10,10))
    tr=np.trace
    for a,Ba in enumerate(B5):
        for b,Bb in enumerate(B5):
            ma,mb=mB[Ba],mB[Bb]; P=[-1j*ma,1j*mb]; ta=TASTE[Ba][0]
            for tb in TASTE[Bb]:
                for pat in PAT:
                    X=[ta if q==0 else tb for q in pat]
                    pre=[np.eye(4)]
                    for x in X: pre.append(pre[-1]@x)
                    suf=[np.eye(4)]
                    for x in reversed(X): suf.append(x@suf[-1])
                    suf=suf[::-1]; s1=0
                    for j in(1,2,3): s1+=c[j]*cc[4-j]/8*(-np.real(sum(P[q] for q in pat[:j])*sum(P[q] for q in pat[j:])))*tr(pre[4])
                    s1-=mum/2*np.real(c[4])*tr(pre[4])
                    for co,l,r,dag in sing:
                        for j in range(5): s1+=co*c[j]*(cc if dag else c)[4-j]*tr(l@pre[j]@r@suf[j])
                    s2=[sum(co*c[j]*(cc if dag else c)[4-j]*tr(l@pre[j])*tr(r@suf[j]) for co,l,r,dag in doub) for j in range(5)]
                    w=4*len(TASTE[Ba])/(4*ma*mb)
                    for x in(1,2):
                        for y in(1,2):
                            q=np.real(s1)*flav(pat,None,x,y)
                            for j in range(5): q=q+np.real(s2[j])*flav(pat,j,x,y)
                            out[:,2*a+x-1,2*b+y-1]+=w*q
    return out
@lru_cache(None)
def poly_for(a,dV,dA,beta):
    D=split([x[0] for x in tab[a]]); bar=sum(len(TASTE[B])*D[B] for B in D)/16
    C=couplings(D); C['C2V']=dV*bar/f**2/16; C['C2A']=dA*bar/f**2/16
    return rawpoly(C,(M/f)**2/2,{B:np.sqrt(M*M+D[B])/f for B in B5},beta)
def solve(a,dV,dA,beta,Ls,n=.5,check=False,e_P=0.):
    D=split([x[0] for x in tab[a]]); bar=sum(len(TASTE[B])*D[B] for B in D)/16
    C=couplings(D); C['C2V']=dV*bar/f**2/16; C['C2A']=dA*bar/f**2/16
    mum=(M/f)**2/2; mB={B:np.sqrt(M*M+D[B])/f for B in B5}
    P=poly_for(a,dV,dA,beta).reshape(4,-1); ev=lambda x:(np.vander([x],4)@P).reshape(10,10)
    if check: print('  two engines at n=2: max dev',np.abs(ev(2)-raw(2,C,mum,mB,beta)).max(),'of',np.abs(ev(2)).max(),' PP block at n=1/2 x 2:',2*np.linalg.solve(np.array([[2*n*n,2*n],[2*n,2*n*n]]),ev(n)[:2,:2]).ravel())
    g=np.array([len(TASTE[B]) for B in B5]); G=np.zeros((10,10))
    for i in range(5): G[2*i:2*i+2,2*i:2*i+2]=g[i]*np.array([[2*n*n,2*n],[2*n,2*n*n]])
    Rm=np.zeros((10,9)); Rm[:9,:9]=np.eye(9); Rm[9,8]=-1/n
    res=[]
    for L in Ls:
        Lf=L/hc*f; one=np.zeros((10,10))
        for i,B in enumerate(B5):
            d={'V':dV,'A':dA}.get(B,0)*bar/f**2; dm=np.sqrt(mB[B]**2+n*d)-mB[B]
            if B=='P': dm=(e_P*1e-3)/f
            one[2*i,2*i]=2*(mB[B]-mB['P']); one[2*i+1,2*i+1]=one[2*i,2*i]+2*dm; one[2*i+1,2*i]=2*dm/n
        T=G@one+ev(n)/Lf**3
        E,U=np.linalg.eig(np.linalg.solve(Rm.T@G@Rm,Rm.T@T@Rm)); w=np.abs(U[:2]).sum(0)/np.abs(U).sum(0)
        o=np.argsort(-w)[:2]; res.append((np.round(E[o]*f*1e3,4),np.round(w[o],2)))
    return res
if __name__=='__main__':
    a=float(sys.argv[1]); Ls=(4,5.5,8)
    D=split([x[0] for x in tab[a]])
    for beta in(1/6,1/4):
        for dV,dA in((0,0),(-1,0),(0,-1),(1,1),(-1,-1)) if beta<.2 else ((0,0),(-1,0)):
            r=solve(a,dV,dA,beta,Ls,check=(dV==dA==0))
            print(f'a={a} beta={beta:.3f} dV/mean={dV:+} dA/mean={dA:+} eps=0:',' | '.join(f'L={L}: {e} w{w}' for L,(e,w) in zip(Ls,r)),flush=True)
    for L in Ls:
        e=1e3*(eps(S16(D,.77))+eps(fv(D,L)))
        for sh in(0,-1,1):
            nd=1e3*.5*M/(128*np.pi**2*F**2)*sum(len(TASTE[B])*D[B] for B in D)/16
            r=solve(a,0,0,1/6,(L,),e_P=e+sh*nd)[0]; print(f'a={a} L={L} eps={e+sh*nd:+.4f} (kappa={sh}):',r[0],flush=True)
