"""Free three-meson part of the isoscalar light vector correlator with taste-split masses (infinite volume, no hairpins, WZW operator).
|<0|j|3>|^2 ~ (E1+E2+E3)^2 |p1 x p2|^2 ;  weight per ordered taste triple n^3-n (commuting) or n^3+n (anticommuting)."""
import numpy as np
from collections import defaultdict
cls=[bin(b).count('1') for b in range(16)]; nm={0:'I',1:'V',2:'T',3:'A',4:'P'}
com=lambda a,b:(cls[a]*cls[b]-bin(a&b).count('1'))%2==0
n=.5; w=defaultdict(float)
for a in range(16):
    for b in range(16):
        w[tuple(sorted((nm[cls[x]] for x in (a,b,a^b)),key='PATVI'.index))]+=((n**3-n) if com(a,b) else (n**3+n))/24
x,wx=np.polynomial.laguerre.laggauss(28); c,wc=np.polynomial.legendre.leggauss(16)
def F(m,t):   # MeV, t in 1/MeV ; p=s*x substitution with scale from the nonrelativistic width
    s=max(np.sqrt(sum(m)/3/t),1/t)*.8
    p=s*x; P1,P2,C=np.meshgrid(p,p,c,indexing='ij'); W=(wx*np.exp(x))[:,None,None]*(wx*np.exp(x))[None,:,None]*wc*s*s
    e1=np.sqrt(P1**2+m[0]**2);e2=np.sqrt(P2**2+m[1]**2);e3=np.sqrt(P1**2+P2**2+2*P1*P2*C+m[2]**2);E=e1+e2+e3
    return (W*P1**4*P2**4*(1-C**2)*E**2/(8*e1*e2*e3)*np.exp(-(E-sum(m))*t)).sum(), sum(m)
r1=.3106/197.327   # fm -> 1/MeV
spl={'0.15':(.1022,.193,.2868,.3678),'0.12':(.0545,.1022,.1591,.2068),'0.09':(.018,.0332,.0487,.0631),'0.06':(.0033,.0063,.0092,.0128)}
for mp in (135.,):
  for a,d in spl.items():
    M=dict(zip('PATVI',np.sqrt(mp**2+np.array((0,)+d)/r1**2)))
    print(f"a={a} fm, M_P={mp:.0f}: masses",{k:round(v) for k,v in M.items()}); 
    print("   lowest thresholds:",[(''.join(k),round(sum(M[q] for q in k)),round(w[k],3)) for k in sorted(w,key=lambda k:sum(M[q] for q in k))[:4]])
    for tf in (1,2,3,4,6,8,12,20):
        t=tf/197.327; f0,e0=F([mp]*3,t); pos=neg=0
        for k,v in w.items():
            f,e=F([M[q] for q in k],t); y=v*f/f0*np.exp(-(e-e0)*t); pos+=y*(y>0); neg+=y*(y<0)
        print(f"   t={tf:2d} fm  ratio to exact-taste, M=M_P: {pos+neg:+.4f}   positive {pos:.4f} negative {neg:.4f}")
