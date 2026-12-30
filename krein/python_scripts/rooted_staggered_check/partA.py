"""Part A: metric and first-order interaction matrix, by three routes."""
import numpy as np, sympy as sp, itertools
from engine import *
rng=np.random.default_rng(1)
Crand={k:rng.normal() for k in('C1','C3','C4','C6','C2V','C2A','C5V','C5A')}
def Hmat(n,beta,M=1.3,parts=('kin','mass','pot'),mode='stag',adj=False):
    """<psi'|H|psi> * F_e^2 L^3 ; F_e^2 = 2 f^2 for the staggered case, f=1"""
    if mode=='stag':
        mod=Model(n,M**2/2,Crand,beta=beta); lam=flavor_basis(n); E=[np.kron(g5,l) for l in lam]; Fe2=2.
    else:  # continuum SU(n): (F^2/4) Tr dU dU^+ with U=exp(i sqrt2 phi/F).  f^2/8 Tr -> rescale: Tr=tr*4 tastes
        mod=Model(n,M**2/2,{},beta=beta); lam=flavor_basis(n,True); E=[np.kron(I4,l) for l in lam]; Fe2=2.
    N=len(lam); t=np.array([np.real(np.trace(l)) for l in lam])
    if adj:
        T=flavor_basis(n)[1]; sym=lambda m:(m+m.T)/2
        psi=[sym(np.real(np.array([[np.trace(T@a@b) for b in lam] for a in lam]))), sym(np.outer([np.real(np.trace(T@a)) for a in lam],t))]
    else: psi=[np.eye(N)]+([np.outer(t,t)] if mode=='stag' else [])
    idx=np.array(list(itertools.product(range(N),repeat=4)))
    w=[np.einsum('ij,kl->ijkl',a,b).ravel() for a in psi for b in psi]
    keep=np.any(np.abs(w)>1e-12 if False else [np.abs(x)>1e-12 for x in w],axis=0)
    idx=idx[keep]; E=np.array(E)
    p0=[-1j*M,-1j*M,1j*M,1j*M]  # out,out,in,in (all incoming), on shell p^2=-M^2
    v=mod.multilinear([E[idx[:,k]] for k in range(4)],lambda a,b:np.real(sum(p0[i] for i in a)*sum(p0[i] for i in b)),parts)
    k=len(psi)
    H=np.array([(x[keep]*v).sum() for x in w]).reshape(k,k)/(4*M*M)*Fe2
    G=np.array([2*(a*b).sum() for a in psi for b in psi]).reshape(k,k)
    return G,H
if __name__=='__main__':
    np.set_printoptions(precision=6,suppress=True)
    # 1. taste potential is constant on Goldstone-taste fields, to all orders
    from scipy.linalg import expm
    def V(S,m):
        Sd=S.conj().T;v=0
        for co,a,b,dag in m._single(): v+=co*np.trace(a@S@b@(Sd if dag else S))
        for co,a,b,dag in m._double(): v+=co*np.trace(a@S)*np.trace(b@(Sd if dag else S))
        return v.real
    m=Model(3,1.,Crand); h=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); h=h+h.conj().T
    print('V(1), V(exp i xi5 phi), V(exp i xi_mu phi):',V(np.eye(12),m),V(expm(1j*np.kron(g5,h)),m),V(expm(1j*np.kron(g[0],h)),m))
    # 2. continuum check, SU(2), and I=2
    print('SU(2) I=0: dE F^2 L^3 =',[float((np.linalg.solve(*Hmat(2,b,mode='cont')))[0,0]) for b in(1/6,1/4)],' Weinberg -7/8')
    for N in(3,4):
        print(f'SU({N}) singlet dE F^2L^3:',float(np.linalg.solve(*Hmat(N,1/6,mode="cont"))[0,0]),'expected -(2N^2-1)/(4N)*... ',-(2*N**2-1)/(4*N))
    M=1.3
    for b in(1/6,1/4,0.4):
        l=np.zeros((2,2));l[0,1]=1; mod=Model(2,M*M/2,{},beta=b); e=np.kron(I4,l)
        p0=[-1j*M,-1j*M,1j*M,1j*M]; pd=lambda a,b:np.real(sum(p0[i] for i in a)*sum(p0[i] for i in b))
        v=mod.multilinear([x[None] for x in(e.T,e.T,e,e)],pd)[0]
        print('I=2 dE F^2 L^3:',v/4/(4*M*M)*2*2,' Weinberg 1/4')   # (1/4)V4 a+a+aa on normalized state gives 2
    # 3. staggered singlet channel, three parametrizations, explicit n
    for n in(1,2,3,4):
        for b in(1/6,1/4,.4):
            G,H=Hmat(n,b)
            A=np.linalg.pinv(G)@H if n==1 else np.linalg.solve(G,H)
            print(f'n={n} beta={b:.3f} G={G.ravel()} H={H.ravel()} eig={np.sort(np.linalg.eigvals(A))} formula={-n/4-np.sqrt(n*n-1)/4,-n/4+np.sqrt(n*n-1)/4}')
    print('potential part alone:',Hmat(3,.4,parts=("pot",))[1].ravel(),' kin:',Hmat(3,.4,parts=("kin",))[1].ravel(),' mass:',Hmat(3,.4,parts=("mass",))[1].ravel())
    for n in(3,4):
        G,H=Hmat(n,1/6,adj=True); print('adjoint n',n,'action',np.linalg.solve(G,H).ravel(),'eig',np.linalg.eigvals(np.linalg.solve(G,H)),'formula',-n/8+np.array([1,-1])*np.sqrt(n*n-4)/8)
    # 4. trace-counting by symbolic derivative action: Y=tr(A B A B), X=tr(A A B B), A_ab=d/dB_ba
    for n in(2,3):
        B=sp.Matrix(n,n,lambda i,j:sp.Symbol(f'b{i}{j}')); D=lambda e,a,b:sp.diff(e,B[b,a]); r=range(n)
        def act(e):
            Y=sum(D(D(e,a,b),c,d)*B[b,c]*B[d,a] for a in r for b in r for c in r for d in r)
            X=sum(D(D(e,a,b),b,c)*B[c,d]*B[d,a] for a in r for b in r for c in r for d in r)
            return sp.expand(Y/8-X/4)
        o=(B*B).trace();t=B.trace()**2
        print('derivative route n=',n, sp.expand(act(o)-(-sp.Rational(n,2)*o+t/4)), sp.expand(act(t)+o/4))
