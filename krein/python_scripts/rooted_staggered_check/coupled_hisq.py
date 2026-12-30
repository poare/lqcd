"""coupled.py with the published HISQ hairpins delta'_A/mean=-0.88(9), delta'_V/mean=0.46(23) (arXiv:1712.09262),
mean = taste-averaged splitting.  Scan of eps_P and of delta'_A; also the 1x1 levels of the axial singlet."""
import sys; from coupled import *
a=float(sys.argv[1]); D=split([x[0] for x in tab[a]]); bar=sum(len(TASTE[B])*D[B] for B in D)/16
print(f"a={a}: M_P=135, connected A,T,V,I masses:",[round(1e3*np.sqrt(M*M+D[B]),1) for B in 'ATVI'],
 ' singlet A, V at n=1/2:',[round(1e3*np.sqrt(max(0,M*M+D[B]+.5*h*bar)),1) for B,h in(('A',-.88),('V',.46))],' singlet A at n=3/4:',round(1e3*np.sqrt(max(0,M*M+D['A']-.66*bar)),1))
unit=1e3*.5*M/(128*np.pi**2*F**2)*bar
for L in(4,5.5,8):
    e=1e3*(eps(S16(D,.77))+eps(fv(D,L)))
    lab={'0':0,'loop':e,'loop-kappa':e-unit,'loop+kappa':e+unit}
    for k,v in lab.items(): 
        r=solve(a,.46,-.88,1/6,(L,),e_P=v)[0]; print(f"  L={L} eps={v:+.4f} ({k}): {r[0]} w{r[1]}")
    print("   dA scan at eps=0:",{dA:solve(a,.46,dA,1/6,(L,))[0][0].tolist() for dA in(-.97,-.79,-.6)})
