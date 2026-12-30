"""All splittings to zero: the 9x9 all-taste matrix must contain the SU(4n) singlet level -(2N^2-1)/N * c with N=4n
(c=1/(4F^2L^3)), at integer n and also at the rooted value n=1/2 (N=2: -7c/2).  Also: full spectra at finite a."""
import coupled; from coupled import *
np.set_printoptions(precision=4,suppress=True,linewidth=170)
full=lambda a,dV,dA,L,n,eP: spectrum(a,dV,dA,L,n,eP)
def spectrum(a,dV,dA,L,n,eP):
    D=split([x[0] for x in tab[a]]); bar=sum(len(TASTE[B])*D[B] for B in D)/16; mB={B:np.sqrt(M*M+D[B])/f for B in B5}
    H=(np.vander([n],4)@poly_for(a,dV,dA,1/6).reshape(4,-1)).reshape(10,10); G=np.zeros((10,10)); one=G.copy(); Lf=L/hc*f
    for i,B in enumerate(B5):
        G[2*i:2*i+2,2*i:2*i+2]=len(TASTE[B])*np.array([[2*n*n,2*n],[2*n,2*n*n]])
        d={'V':dV,'A':dA}.get(B,0)*bar/f**2; dm=np.sqrt(mB[B]**2+n*d)-mB[B] if B!='P' else eP*1e-3/f
        one[2*i,2*i]=2*(mB[B]-mB['P']); one[2*i+1,2*i+1]=one[2*i,2*i]+2*dm; one[2*i+1,2*i]=2*dm/n
    R=np.zeros((10,9)); R[:9,:9]=np.eye(9); R[9,8]=-1/n
    return np.linalg.eigvals(np.linalg.solve(R.T@G@R,R.T@(G@one+H/Lf**3)@R))*f*1e3
tab[0.]=[(0,0)]*7
from numerics import c
for n in(2,3,.75,.5):
    N=4*n; E=np.sort_complex(spectrum(0.,0,0,5.5,n,0)/(c(5.5)*1e3)); print(f'n={n}: levels/c',E,' expected singlet',-(2*N*N-1)/N)
for a in(.15,.12,.09,.06):
    D=split([x[0] for x in tab[a]])
    for L in(4,5.5,8):
        s=[]
        for name,eP in(('0',0),('loop',1e3*(eps(S16(D,.77))+eps(fv(D,L))))):
            E=spectrum(a,.46,-.88,L,.5,eP); s.append(f"eps={eP:+.3f}: complex pairs {[complex(np.round(x,3)) for x in E if x.imag>1e-9]}")
        print(a,L,' ; '.join(s))
