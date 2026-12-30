"""I=0 taste-singlet two-meson threshold levels, M_P=135 MeV, F=92.2 MeV, HISQ splittings (1212.4768 Table XIV, ms/5 ensembles).
Vector/axial hairpins set to zero except where stated; taste-breaking quartic vertices omitted; nonzero momenta omitted."""
import io, contextlib, numpy as np
with contextlib.redirect_stdout(io.StringIO()): from two_pion import H
r1=.3106/197.327; MP=135.; F=92.2; n=.5
spl={'0.15':(.1022,.193,.2868,.3678),'0.12':(.0545,.1022,.1591,.2068),'0.09':(.018,.0332,.0487,.0631),'0.06':(.0033,.0063,.0092,.0128)}
def lev(d,L,eps=0.):          # eps = M_eta(P)-M_pi(P) in MeV
    g=1/(4*F**2*(L/197.327)**3); M=np.sqrt(MP**2+np.array((0,)+tuple(d))/r1**2)
    w=np.linalg.eigvals(H(n,M,[eps/n,0,0,0,900/n],g))-2*MP; return g,w[np.argsort(w.real)]
for a,d in spl.items():
    for L in (3.,4.,5.5,8.):
        g,w=lev(d,L); k=g/4
        print(f"a={a} L={L} fm kappa={k:.3f} MeV; lowest three shifts (MeV):",np.round(w[:3],3),"; continuum I=0 shift",round(-3.5*g,2))
print("critical common rescaling x of the 0.12 fm splittings, L=5.5: ",end='')
xs=np.geomspace(1e-3,1,2000); f=[abs(lev(np.array(spl['0.12'])*x,5.5)[1][:3].imag).max()>1e-9 for x in xs]
print("complex for x in",[(round(xs[i],4),) for i in range(1,len(xs)) if f[i]!=f[i-1]], "at x=1:",f[-1])
print("hairpin window eps (MeV) for a=0.12, L=5.5:",end=' ')
es=np.linspace(-1,3,4001); f=[abs(lev(spl['0.12'],5.5,e)[1][:2].imag).max()>1e-9 for e in es]
print([round(es[i],3) for i in range(1,len(es)) if f[i]!=f[i-1]], " leading-order window:",[round(c*lev(spl['0.12'],5.5)[0]/4/2,3) for c in (3-12**.5,3+12**.5)])
