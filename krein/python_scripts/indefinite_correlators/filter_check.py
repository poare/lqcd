"""Checks of the recipe: (a) CD-kernel criterion for the energy of one ghost equals positivity of the filtered Hankel matrix;
(b) D^2 C with D=S+S^-1-2cosh(M) kills the double pole at finite time extent and multiplies other levels by (2coshE-2coshM)^2;
(c) noise cost: effective mass of the filtered correlator."""
import numpy as np, mpmath as mp
from exact_bounds import corr, filt, disc, lamM, MV, ME, pos, b0, b1
mp.mp.dps = 80
for q in (3, 4, 5):
    C = [corr(t) for t in range(2*q+1)]; H = mp.matrix(q+1, q+1)
    for i in range(q+1):
        for j in range(q+1): H[i, j] = C[i+j]
    Hi = H**-1; bad = 0; kmin = 0
    for i in range(1, 500):
        y = mp.mpf(i)/500; v = mp.matrix([y**j for j in range(q+1)]); K = (v.T*Hi*v)[0]
        a = K < 0; kmin = min(kmin, K); m = filt(C, y)
        F = mp.matrix(q, q)
        for r in range(q):
            for s in range(q): F[r, s] = m[r+s]
        b = min(mp.eigsy(F, eigvals_only=True)) >= 0; bad += a != b
    print(f'(a) q={q}: disagreements {bad}/499; lower bound on |negative weight| {mp.nstr(-1/kmin, 5)}')
Tt = 64; t = np.arange(0, Tt+1); M = float(MV); B0, B1 = float(b0), float(b1)
P = [(float(E), float(w)) for E, w in pos]
wrap = lambda g: g(t)+g(Tt-t)
C = sum(w*wrap(lambda s, E=E: np.exp(-E*s)) for E, w in P)+wrap(lambda s: (B0+B1*s)*np.exp(-M*s))
D = lambda c, M: c[2:]+c[:-2]-2*np.cosh(M)*c[1:-1]
CF = D(D(C, M), M); tt = t[2:-2]
want = sum(w*(2*np.cosh(E)-2*np.cosh(M))**2*(np.exp(-E*tt)+np.exp(-E*(Tt-tt))) for E, w in P)
print('(b) max relative error', np.max(abs(CF-want)/want))
rng = np.random.default_rng(0)
for rel in (1e-2, 1e-3, 1e-4):
    s = rel*abs(C[1]); cov = s*s*.9**abs(t[:, None]-t[None]); L = np.linalg.cholesky(cov)
    m = []
    for _ in range(2000):
        c = D(D(C+L@rng.standard_normal(Tt+1), M), M); m.append(c)
    m = np.array(m); err = m.std(0); print(f'(c) rel={rel:g} signal/noise of filtered correlator at t=2..12:', np.round(CF[:11]/err[:11], 1))
print('   effective mass of exact filtered correlator t=2..12', np.round(np.log(CF[:11]/CF[1:12]), 3), 'true', float(ME))
