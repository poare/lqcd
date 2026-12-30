"""Off-diagonal correlator C_ab with overlaps of both signs. Compare: C_ab alone with known sign-change energies,
and C_aa, C_bb, C_ab together with a positive 2x2 matrix density (rank-one atoms (cos th, sin th) on a grid)."""
import numpy as np
from scipy.stats import chi2 as c2
from noisy_bounds import nnls, chimin, interval, Eg
Es = np.array([.3, .5, .75, 1., 1.3, 1.7, 2.2]); za = np.array([1, .8, .9, .7, .8, .6, .7]); zb = np.array([.6, -.9, .5, -.8, .7, -.6, .5])
T = 20; t = np.arange(1, T+1); f = lambda e: np.exp(-(e-.5)**2/.02); truth = (za*zb*f(Es)).sum()
E = Eg[Eg > .1]; th = np.linspace(-np.pi/2, np.pi/2, 48, endpoint=False)
k = np.exp(-np.outer(t, E)); ca, sa = np.cos(th), np.sin(th)
K3 = np.vstack([np.einsum('te,h->teh', k, g).reshape(T, -1) for g in (ca**2, sa**2, ca*sa)]); F3 = np.einsum('e,h->eh', f(E), ca*sa).ravel()
cuts = [.4, .625, .875, 1.15, 1.5, 1.95]; sgn = np.array([(-1)**sum(e > c for c in cuts) for e in E])
print('truth', round(truth, 4))
for rel in (1e-2, 1e-3, 1e-4):
    for seed in range(2):
        rng = np.random.default_rng(seed); ds = []; cs = []
        for w in (za**2, zb**2, za*zb):
            C = (w*np.exp(-np.outer(t, Es))).sum(1); s = rel*np.sqrt((za**2*np.exp(-np.outer(t, Es))).sum(1)*(zb**2*np.exp(-np.outer(t, Es))).sum(1))
            cov = np.outer(s, s)*.9**abs(t[:, None]-t[None]); ds.append(C+np.linalg.cholesky(cov)@rng.standard_normal(T)); cs.append(cov)
        cov3 = np.zeros((3*T, 3*T))
        for i in range(3): cov3[i*T:(i+1)*T, i*T:(i+1)*T] = cs[i]
        a = interval(K3, np.concatenate(ds), cov3, F3, c2.ppf(.95, 3*T), truth, span=1e3)
        b = interval(k*sgn, ds[2], cs[2], f(E)*sgn, c2.ppf(.95, T), truth, span=1e3)
        sh = lambda r: "excluded (grid too coarse for this precision)" if r is None else str(np.round(r, 3))
        print(f"rel={rel:g} seed={seed}: 2x2 matrix positivity {sh(a)} | C_ab alone, six known sign changes {sh(b)}", flush=True)
