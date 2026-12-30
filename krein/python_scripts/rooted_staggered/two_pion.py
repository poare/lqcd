"""Threshold two-meson Hamiltonian of rooted staggered ChPT at n = N/4 replicas-times-flavors.
V = -g [ Tr(A+A+AA) - 1/2 Tr(A+ A A+ A) ], g = 1/(4 F^2 L^3).  States X = tr phi phi, Y = (tr phi)^2 per taste orbit."""
import numpy as np, itertools, sympy as sp
# --- (a) brute-force Fock-space check at integer n, single taste, U(n)
def brute(n):
    # two-boson states as symmetric tensors S[(ij),(kl)] ; A+_{ij}: index pair p=(i,j)
    p=lambda i,j:i*n+j
    D=n*n
    def V(S):  # S symmetric D x D, state = sum S_pq A+_p A+_q ; A_{ij} annihilates A+_{ji}
        S4=S.reshape(n,n,n,n); 
        # A_{cd}A_{da}|S> = 2 S[(d,c),(a,d)] ;  V1 -> A+_{ab}A+_{bc}
        W=2*np.einsum('dcad->ca',S4)
        V1=np.einsum('ca,be->abec',W,np.eye(n))      # placeholder order a b b' c with b=b'
        V1=V1.reshape(D,D)
        # V2: A+_{ab}A+_{cd}A_{bc}A_{da} ; A_{bc}A_{da}|S> = 2 S[(c,b),(a,d)]
        V2=2*np.einsum('cbad->abcd',S4).reshape(D,D)
        R=-(V1-0.5*V2); return (R+R.T)/2
    I=np.eye(n)
    X=np.einsum('il,jk->ijkl',I,I).reshape(D,D); Y=np.einsum('ij,kl->ijkl',I,I).reshape(D,D)
    def coef(R,b):
        c,res,_,_=np.linalg.lstsq(np.array([v.ravel() for v in b]).T,R.ravel(),rcond=None)
        assert np.allclose(sum(ci*v for ci,v in zip(c,b)),R); return c
    sing=np.array([coef(V(s),(X,Y)) for s in (X,Y)]).T
    # adjoint u=0,D=1
    Xa=np.zeros((n,)*4); Ya=np.zeros((n,)*4)
    for s in range(n): Xa[0,s,s,1]+=1; Ya[0,1,s,s]+=1
    sy=lambda T:(T.reshape(D,D)+T.reshape(D,D).T)/2
    Xa,Ya=sy(Xa),sy(Ya)
    adj=np.array([coef(V(s),(Xa,Ya)) for s in (Xa,Ya)]).T
    return sing,adj
for n in (3,4,5):
    s,a=brute(n)
    assert np.allclose(s,-np.array([[2*n,1],[-1,0]])),s
    assert np.allclose(a,-np.array([[n,1],[-1,0]])),a
print("brute force n=3,4,5 agrees: singlet -g[[2n,1],[-1,0]], adjoint -g[[n,1],[-1,0]]")
for nm,tr in (("singlet",1.0),("adjoint",0.5)):
    print(nm,"eigenvalues of V/g at n=1/2:",np.linalg.eigvals(-np.array([[tr,1],[-1,0]])))
# --- (b) all tastes
T=['P','A','T','V','I']; d=np.array([1,4,6,4,1])
cls=[bin(b).count('1') for b in range(16)]        # subset of {1..4}; gamma products
def sgn(a,b):  # commutation sign of gamma_a, gamma_b
    return (-1)**(cls[a]*cls[b]-bin(a&b).count('1'))
orb={'I':0,'V':1,'T':2,'A':3,'P':4}
mem={t:[a for a in range(16) if cls[a]==orb[t]] for t in T}
s=np.array([[sum(sgn(b,mem[t2][0]) for b in mem[t1]) for t2 in T] for t1 in T])
def H(n,M,h,g):
    V=np.zeros((10,10))
    for i in range(5):
        V[:5,i]-=g*n*d[i]/2; V[5:,i]+=g*s[i]/4
        V[:5,5+i]-=g*d[i]/2; V[:5,5+i]+=g*s[i]/4
        V[i,i]+=2*M[i]; V[5+i,5+i]+=2*M[i]+2*n*h[i]; V[5+i,i]+=2*h[i]
    return V
def Gram(n): return np.block([[np.diag(2*n*n*d),np.diag(2*n*d)],[np.diag(2*n*d),np.diag(2*n*n*d)]]).astype(float)
n=.5; G=Gram(n)
K=H(n,np.zeros(5),[0,.3,0,.2,5],1.); assert np.allclose(G@K,(G@K).T); print("G-self-adjoint: ok; signature of G at n=1/2:",(np.linalg.eigvalsh(G)>0).sum(),"+",(np.linalg.eigvalsh(G)<0).sum(),"-")
print("exact taste, eta' heavy, g=1:",np.round(np.sort_complex(np.linalg.eigvals(H(n,np.zeros(5),[0,0,0,0,1e7],1.)))[:9],4))
if __name__=="__main__":
    # Table I of arXiv:0707.2402 (asqtad a=0.12 fm); F and L are inputs assumed here
    M=np.array([.1594,.2342,.2694,.2966,.3205]); Me=np.array([.1594,.1843,.2694,.2825,3.]); L=24; F=.060
    M2=M**2; g=1/(4*F**2*L**3); print("g (lattice units)",g)
    for x in (1,.3,.1,.03,.01,.003,.001,1e-4,1e-5):
        m=np.sqrt(M2[0]+x*(M2-M2[0])); me=np.sqrt(M2[0]+x*(Me**2-M2[0])); me[4]=3.
        w,U=np.linalg.eig(H(n,m,(me-m)/n,g)); k=np.argsort(w.real)[:9]
        nr=[(U[:,j].conj()@G@U[:,j]).real/np.linalg.norm(U[:,j])**2 for j in k]
        print(f"x={x:g}"," ".join(f"{(w[j]-2*m[0])/g:.3f}[{'+' if q>1e-9 else '-' if q<-1e-9 else '0'}]" for j,q in zip(k,nr)))
