"""One-loop self-energy of Goldstone-taste mesons by brute force, all 16 tastes, hairpins resummed exactly.

The loop runs over tree-level mass eigenmodes e_i (f=1, L = 1/2 sum (d pi_i)^2 + 1/2 m_i^2 pi_i^2).
Pi = (1/2) sum_i V4(e,e,e_i,e_i) with p^2=-M^2 on shell and int q^2/(q^2+m^2) = -m^2 G(m^2) (dimensional regularization).
G(m^2) is replaced by an ARBITRARY function: the comparison is then an identity between coefficients,
and it does not rely on the form of the tadpole.
Claim:  M_S^2 - M_NS^2 = -(n M^2/2 f^2) [G_P + 6 G_T + G_I - 4 G_V - 4 G_A],  G_B at the flavor-NONsinglet (connected) masses.
"""
import numpy as np
from engine import *
def run(n,beta,C,mum,m0sq,G,show=False):
    mod=Model(n,mum,C,m0sq=m0sq,beta=beta); lam=flavor_basis(n)
    M2=mod.mass2(np.kron(g5,lam[0]))
    ext=[np.kron(g5,l) for l in lam]
    modes=[(B,k,np.kron(t,l)) for B,ts in TASTE.items() for t in ts for k,l in enumerate(lam)]
    ms=np.array([mod.mass2(e) for _,_,e in modes]); E=np.array([e for *_,e in modes])
    def Pi(e):
        X=[np.broadcast_to(e,E.shape)]*2+[E,E]
        # legs 0,1: +p,-p ; legs 2,3: +q,-q ; p.q averages to zero
        sg=[1,-1,1,-1]
        def pd(a,b):
            pa=sum(sg[i] for i in a if i<2);pb=sum(sg[i] for i in b if i<2)
            qa=sum(sg[i] for i in a if i>1);qb=sum(sg[i] for i in b if i>1)
            return pa*pb*(-M2)+qa*qb*(-ms)
        return .5*(mod.multilinear(X,pd)*G(ms)).sum()
    P=[Pi(e) for e in (ext[:1]+ext[1:2]+ext[-1:] if n>1 else ext[:1])]
    con={B:mod.mass2(np.kron(TASTE[B][0],lam[1])) for B in TASTE} if n>1 else None
    if con is None: # connected masses do not depend on n
        con={B:Model(2,mum,C,beta=beta).mass2(np.kron(TASTE[B][0],flavor_basis(2)[1])) for B in TASTE}
    sing={B:mod.mass2(np.kron(TASTE[B][0],lam[0])) for B in TASTE}
    S=sum(w*G(con[B]) for B,w in dict(P=1,T=6,I=1,V=-4,A=-4).items())
    # flavored meson: -(M^2/2f^2) sum_B s_B D_B, D_B = (G(singlet)-G(connected))/n  [Aubin-Bernard structure]
    fNS=-(M2/2)*sum(w*(G(sing[B])-G(con[B]))/n for B,w in dict(P=1,T=6,I=1,V=-4,A=-4).items())
    run.fNS=fNS
    if show: print(' connected m^2',{k:round(float(v),4) for k,v in con.items()},'\n singlet m^2  ',{k:round(float(v),4) for k,v in sing.items()})
    return M2,P,-(n*M2/2)*S,con
if __name__=='__main__':
    rng=np.random.default_rng(7)
    G=lambda x: np.sin(3.1*x)+x*x*.37+.9      # arbitrary, deliberately not a chiral log
    for trial in range(3):
        C={k:.02*rng.normal() for k in('C1','C3','C4','C6','C2V','C2A','C5V','C5A')}; mum=.5*rng.uniform(.5,1.5); m0=rng.uniform(.5,3)
        for n in((1,2,3) if trial==0 else (2,)):
            for b in(1/6,1/4,.4):
                M2,P,f,con=run(n,b,C,mum,m0,G,show=(b==1/6))
                if n==1: print(f'n=1 beta={b:.3f} Pi_S={P[0]:.10f} formula={f+run.fNS:.10f}')
                else: print(f'n={n} beta={b:.3f} Pi_S={P[0]:.8f} Pi_NS={P[1]:.8f},{P[2]:.8f}  diff={P[0]-P[1]:.10f} formula={f:.10f}  Pi_NS formula={run.fNS:.8f}')
    print('\nzero quark mass: M^2, Pi_S, Pi_NS, diff'); M2,P,f,_=run(2,.4,C,1e-9,m0,G); print(M2,P,P[0]-P[1])
    print('\ncontinuum limit (all C=0), heavy eta-prime kept: '); M2,P,f,_=run(2,.4,{},mum,m0,G); print('diff',P[0]-P[1],'formula',f)
    # n=1 singlet versus extrapolation of Pi_NS and the formula: polynomial in n at fixed tree masses is not used.
    print('\ndropping hairpins and m0:'); C0={k:(0 if k[1] in'25' else v) for k,v in C.items()}
    M2,P,f,_=run(2,1/6,C0,mum,0.,G); print('diff',P[0]-P[1],'formula',f)
    # published check: Aubin-Bernard flavored-pion mass, n degenerate flavors, unrooted, from the same code
    print('\nscale dependence: sum s_B m_B^2 =',end=' '); con=run(2,1/6,C,mum,m0,G)[3]
    print(con['P']+6*con['T']+con['I']-4*con['V']-4*con['A'],' -128 C1 =',-128*C['C1'])
