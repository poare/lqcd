"""Partially quenched isovector scalar (a0) correlator, bubble of hep-lat/0407037 Eq. (8) in a box, continuous time,
plus an a0 pole. Counts sign changes of the spectral measure and of its iterated integrals from the high-energy side."""
import numpy as np, itertools, collections
Nf = 2; m02 = 0.36; DD = Nf*m02/3
def levels(MV, MS, L, kmax2, Za0, ma0=0.88):
    ME2 = MS**2+DD; MVS2 = (MV**2+MS**2)/2; x = ME2-MV**2
    A = DD*(MS**2-MV**2)/x; C = DD*(MS**2-ME2)/x**2; B = -C
    shells = collections.Counter(a*a+b*b+c*c for a, b, c in itertools.product(range(-7, 8), repeat=3))
    lev = []; dip = []
    for n2 in sorted(shells):
        if n2 > kmax2: break
        k2 = n2*(2*np.pi/L)**2; g = shells[n2]/L**3; E = np.sqrt(k2+MV**2); Es = np.sqrt(k2+MVS2); Ee = np.sqrt(k2+ME2)
        lev += [(2*Es, g*Nf/(4*Es**2), f'VS{n2}'), (E+Ee, -g*4/Nf*C/(4*E*Ee), f'Veta{n2}'), (2*E, -g*4/Nf*(A/(8*E**4)+B/(4*E*E)), f'VV{n2}')]
        dip.append((2*E, -g*4/Nf*A/(8*E**3), n2))   # coefficient of t e^{-2Et}
    lev.append((ma0, Za0, 'a0')); return lev, dip
def signchanges(lev, dip, t0, order, Ecut):
    h = 1e-4; a = [(E, w*np.exp(-E*t0)) for E, w, _ in lev]
    # t e^{-Et}=-d/dE: w t e^{-Et} e^{-E t0}; dipole at fixed t0 weight: (t+t0) e^{-E(t+t0)}
    for E, w, _ in dip:
        a += [(E, w*t0*np.exp(-E*t0)), (E-h, w*np.exp(-E*t0)/(2*h)), (E+h, -w*np.exp(-E*t0)/(2*h))]
    a = sorted((np.exp(-E), w) for E, w in a if E < Ecut); x = np.array([p[0] for p in a]); w = np.array([p[1] for p in a])
    # order-fold integral G_m(l)=int_0^l (l-x)^{m-1}/(m-1)! dmu
    if order == 0: v = w[abs(w) > 0]
    else:
        g = np.unique(np.concatenate([x, x+1e-7, np.linspace(x[0], 1, 4000)])); from math import factorial
        v = np.array([(w[x <= l]*(l-x[x <= l])**(order-1)).sum()/factorial(order-1) for l in g]); v = v[abs(v) > 1e-12*abs(v).max()]
    s = np.sign(v); s = s[s != 0]; return int((s[1:] != s[:-1]).sum())
if __name__ == '__main__':
    for MV, MS in ((0.2, 0.3), (0.25, 0.3), (0.3, 0.3), (0.3, 0.2)):
        for L in (16, 24, 32):
            lev, dip = levels(MV, MS, L, 40, 0.004)
            t = np.arange(1, 25); Cc = sum(w*np.exp(-E*t) for E, w, _ in lev)+sum(w*t*np.exp(-E*t) for E, w, _ in dip)
            Ecut = 1.9
            print(f'MV={MV} MS={MS} L={L} C(1),C(8),C(16)=', np.array2string(Cc[[0, 7, 15]], precision=3), 'zeros of C on t=1..24:', int((np.sign(Cc[1:]) != np.sign(Cc[:-1])).sum()),
                  '| sign changes, order 0..4 at t0=2:', [signchanges(lev, dip, 2, m, Ecut) for m in range(5)], ' t0=4:', [signchanges(lev, dip, 4, m, Ecut) for m in range(5)])
    print(sorted((round(float(E), 3), float('%.3g' % w), n) for E, w, n in levels(.2, .3, 24, 4, .004)[0]))
