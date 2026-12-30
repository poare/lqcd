"""epsilon for published HISQ splittings (arXiv:1212.4768, light-light, m_s/5 ensembles) and part C."""
import numpy as np
from scipy.special import kn
F=.0922; M=.135; hc=.1973270; r1=.3106/hc   # GeV, GeV^-1
tab={.15:[(.1000,.0071),(.1033,.0008),(.1959,.0029),(.1901,.0057),(.2855,.0046),(.2872,.0114),(.3678,.0441)],
     .12:[(.0553,.0028),(.0542,.0011),(.1031,.0021),(.1013,.0048),(.1516,.0032),(.1616,.0072),(.2068,.0172)],
     .09:[(.0180,.0019),(.0180,.0005),(.0335,.0010),(.0328,.0026),(.0493,.0014),(.0485,.0032),(.0631,.0051)],
     .06:[(.0031,.0005),(.0033,.0001),(.0062,.0002),(.0064,.0006),(.0090,.0003),(.0093,.0007),(.0128,.0007)]}
def split(v):
    v=np.asarray(v)/r1**2
    return dict(P=0*v[0],A=(v[0]+3*v[1])/4,T=(v[2]+v[3])/2,V=(v[4]+3*v[5])/4,I=v[6])
W=dict(P=1,A=-4,T=6,V=-4,I=1); DEG=dict(P=1,A=4,T=6,V=4,I=1)
def S16(D,lam,M=M): return sum(W[B]*(M*M+D[B])*np.log((M*M+D[B])/lam**2) for B in W)   # 16 pi^2 S
r2=np.array([i*i+j*j+k*k for i in range(-6,7) for j in range(-6,7) for k in range(-6,7) if (i,j,k)!=(0,0,0)])
def fv(D,L,M=M):  # finite-volume part of 16 pi^2 S; 16pi^2 dG = 4 m^2 sum K1(r m L)/(r m L)
    t=0
    for B in W:
        m=np.sqrt(M*M+D[B]); x=np.sqrt(r2)*m*L/hc; t+=W[B]*4*m*m*np.sum(kn(1,x)/x)
    return t
eps=lambda S,n=.5: -n*M/(128*np.pi**2*F**2)*S     # GeV
c=lambda L: 1/(4*F**2*(L/hc)**3)
def levels(n,e,cc):
    d=4*e*e+2*cc*e*(n*n-1)/n+cc*cc*(n*n-1)/4
    return e-cc*n/4+.5*np.sqrt(complex(d)),e-cc*n/4-.5*np.sqrt(complex(d))
if __name__=='__main__':
    rng=np.random.default_rng(3); n=.5; k=1e3
    print('prefactor nM/(128 pi^2 F^2) =',n*M/(128*np.pi**2*F**2),'GeV^-1')
    out={}
    for a,t in tab.items():
        D=split([x[0] for x in t]); bar=sum(DEG[B]*D[B] for B in D)/16
        sm=[split([rng.normal(*x) for x in t]) for _ in range(4000)]
        lin=6*D['T']+D['I']-4*D['V']-4*D['A']; lins=np.std([6*d['T']+d['I']-4*d['V']-4*d['A'] for d in sm])
        row=[k*eps(S16(D,l)) for l in(.5,.77,1.)]; sd=[k*np.std([eps(S16(d,l)) for d in sm]) for l in(.5,.77,1.)]
        d=bar/2.  # equal-spacing illustration: Delta = delta*(0,1,2,3,4); mean over 16 tastes = 2 delta
        eq=k*eps(S16(dict(P=0,A=d,T=2*d,V=3*d,I=4*d),.77))
        NDA=k*n*M/(128*np.pi**2*F**2)*bar
        out[a]=(row,sd,NDA)
        print(f"a={a} Delta(GeV^2)={ {B:round(float(v),5) for B,v in D.items()} } mean={bar:.5f}  6T+I-4V-4A={lin:.4f}+-{lins:.4f}")
        print("   eps(MeV) at Lam=.5,.77,1:",np.round(row,4),'stat',np.round(sd,4),' equal-spacing',round(eq,4),' local kappa=1:',round(NDA,4),' kappa=4:',round(4*NDA,4))
        print("   finite-volume piece (MeV) L=4,5.5,8:",[round(k*eps(fv(D,L)),4) for L in(4,5.5,8)])
        # strange mixing: second order in S_ls; n_s=1/4, m_s/m_l=27.3
        ms2=M*M*27.3; mls=(M*M+ms2)/2
        for l in(.5,.77,1.):
            Sls=sum(W[B]*(mls+D[B])*np.log((mls+D[B])/l**2) for B in W)/(16*np.pi**2); f2=2*F*F
            off=M*M*np.sqrt(.5*.25)*Sls/(2*f2); print(f"   strange Lam={l}: 16pi^2 S_ls={Sls*158:.5f}, d eps={k*off**2/(M*M-ms2)/(2*M):.2e} MeV",end=';')
        print()
    print('\nPart C, n=1/2: eps window for complex levels: [1-n^2 -+ sqrt(1-n^2)]/(4n) =',[(1-n*n+s*np.sqrt(1-n*n))/(4*n) for s in(-1,1)])
    for L in(4,5.5,8):
        cc=c(L)*k; print(f"L={L}: c={cc:.3f} MeV, complex for {-.0580127*cc:.4f} < eps < {.8080127*cc:.4f} MeV; eps=0 levels {levels(n,0,cc)}")
        for a in tab:
            D=split([x[0] for x in tab[a]]); e=out[a][0][1]; ef=e+k*eps(fv(D,L)); kap=(-.0580127*cc-ef)/out[a][2]
            print(f"   a={a}: eps={e:.4f} (+FV {ef:.4f}) levels {np.round(levels(n,ef,cc),4)}; local kappa needed for real: < {kap:.2f} or > {(.8080127*cc-ef)/out[a][2]:.2f}")
