"""Bounds on a Gaussian-smeared PQ scalar density when only an iterated integral of lambda^{t0} mu is assumed positive.
Order m: G_m(l)=int_0^l (l-x)^{m-1}/(m-1)! dmu_{t0}(x) >= 0. No states below Eb assumed."""
import numpy as np
from scipy.stats import chi2 as c2
from noisy_bounds import nnls, chimin, interval
from a0_tower import levels
MV, MS, L = .2, .3, 24
lev, dip = levels(MV, MS, L, 60, 0.004); T = 20; t0 = 2; t = np.arange(t0, t0+T); n = t-t0
C = sum(w*np.exp(-E*t) for E, w, _ in lev)+sum(w*t*np.exp(-E*t) for E, w, _ in dip)
E0, sg, Eb = .88, .1, .35; scale = 1e3
f = lambda e: np.exp(-(e-E0)**2/(2*sg**2)); f1 = lambda e: -(e-E0)/sg**2*f(e); f2 = lambda e: ((e-E0)**2/sg**4-1/sg**2)*f(e)
truth = scale*(sum(w*f(E) for E, w, _ in lev)-sum(w*f1(E) for E, w, _ in dip)); a0only = scale*.004
def Fd(e):  # F(l)=f l^{-t0} and first two l-derivatives
    x = np.exp(e*t0); F = f(e)*x; Fe = (f1(e)+t0*f(e))*x; Fee = (f2(e)+2*t0*f1(e)+t0**2*f(e))*x
    return F, -np.exp(e)*Fe, np.exp(2*e)*(Fee+Fe)
def fall(n, l, m):
    r = np.ones(len(n))
    for j in range(m): r = r*(n-j)
    return r*np.where(n >= m, l**np.maximum(n-m, 0.), 0)
def klass(m, neg_energies=()):
    E = np.concatenate([np.arange(Eb, 2, .01), np.arange(2, 6, .05)]); l = np.exp(-E); K = []; F = []
    for e, x in zip(E, l): K.append((-1)**m*fall(n, x, m)); F.append((-1)**m*Fd(e)[m])
    lb = np.exp(-Eb)
    for k in range(m):
        for s in (1, -1): K.append(s*fall(n, lb, k)); F.append(s*Fd(Eb)[k])
    for e in neg_energies:
        x = np.exp(-e)
        for k in (0, 1):
            for s in (1, -1): K.append(s*fall(n, x, k)); F.append(s*Fd(e)[k])
    return np.array(K).T*1., np.array(F)*1.
if __name__ == '__main__':
    print('truth x1e3', round(truth, 3), 'a0 alone', a0only, 'nonzero ghost levels', len(dip))
    thr = c2.ppf(.95, T)
    ghosts = [e for e, _, _ in dip if e < 1.9]
    for rel in (1e-2, 1e-3, 1e-4):
        sig = rel*abs(C[0])*np.exp(-MV*n); cov = np.outer(sig, sig)*.9**abs(n[:, None]-n[None])
        for seed in range(3):
            d = C+np.linalg.cholesky(cov)@np.random.default_rng(seed).standard_normal(T); out = []
            for name, (K, F) in (('order0', klass(0)), ('order1', klass(1)), ('order2', klass(2)), ('ghosts k2<=1 known', klass(0, ghosts[:2])), (f'all {len(ghosts)} ghosts<1.9 known', klass(0, ghosts))):
                c = chimin(K*1., d, cov)
                if c > thr: out.append(f'{name}: chi2={c:.3g} excluded'); continue
                r = interval(K, d, cov, scale*F, thr, truth, span=1e5); out.append(f'{name}: [{r[0]:.3g},{r[1]:.3g}]')
            print(f'rel={rel:g} seed={seed}', ' | '.join(out), flush=True)
