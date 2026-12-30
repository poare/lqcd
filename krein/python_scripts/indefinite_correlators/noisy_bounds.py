"""Noisy-data bounds by non-negative least squares. Same synthetic correlator S(t) as exact_bounds.py (times 1..T).
Interval for int f dmu = all values v whose best chi^2 over the allowed class is <= chi2min_allowed threshold."""
import numpy as np, sys
from scipy.optimize import brentq
from scipy.stats import chi2 as c2
from exact_bounds import pos, b0, b1, MV, ME
def nnls(A, b, maxiter=3000):
    """Lawson-Hanson with QR-based least squares (scipy 1.13 uses normal equations and fails here)."""
    m, n = A.shape; Pset = np.zeros(n, bool); x = np.zeros(n); r = b.copy()
    tol = 1e-9*max(1, np.linalg.norm(b)); rn = np.linalg.norm(r)
    for it in range(maxiter):
        w = A.T@r; w[Pset] = -np.inf; j = int(np.argmax(w))
        if w[j] <= tol: break
        Pset[j] = True
        while True:
            idx = np.flatnonzero(Pset); z = np.linalg.lstsq(A[:, idx], b, rcond=1e-13)[0]
            if (z > 0).all(): x[:] = 0; x[idx] = z; break
            bad = z <= 0; al = np.min(x[idx][bad]/(x[idx][bad]-z[bad]+1e-300))
            x[idx] += al*(z-x[idx]); drop = idx[(x[idx] <= 1e-13*max(1e-300, x.max())) & bad]
            if len(drop) == 0: drop = idx[bad][:1]
            x[drop] = 0; Pset[drop] = False
            if not Pset.any(): break
        r = b-A@x; new = np.linalg.norm(r)
        if new > rn-1e-10*max(1, rn): break
        rn = new
    return x, np.linalg.norm(b-A@x)
P = [(float(E), float(w)) for E, w in pos]; b0, b1, MV, ME = map(float, (b0, b1, MV, ME))
def data(T, rel, rng, rho=0.9):
    """constant absolute error rel*|S(1)| (disconnected-type noise), correlation rho^|dt|"""
    t = np.arange(1, T+1); C = sum(w*np.exp(-E*t) for E, w in P)+(b0+b1*t)*np.exp(-MV*t)
    sig = rel*abs(C[0]); cov = sig**2*rho**abs(t[:, None]-t[None])
    return t, C, C+np.linalg.cholesky(cov)@rng.standard_normal(T), cov
Eg = np.concatenate([np.arange(0.01, 1.5, 0.01), np.arange(1.5, 5, 0.05)])
def cols(t, y=None, free=True, Emin=0.0, neg=None):
    """columns and energies of the allowed class. y: ghost energy, with free delta and dipole there."""
    E = Eg[Eg >= Emin-1e-9]; K = np.exp(-np.outer(t, E)); F = [('d', e, 1.) for e in E]
    if y is not None:
        g = np.exp(-y*t); K = np.column_stack([K, g, -g, t*g, -t*g]); F += [('d', y, 1.), ('d', y, -1.), ('p', y, 1.), ('p', y, -1.)]
    return K, F
def fvals(F, f, df): return np.array([s*(f(e) if k == 'd' else -df(e)) for k, e, s in F])  # t e^{-Et} = -d/dE
def chimin(K, d, cov, fv=None, v=None):
    L = np.linalg.cholesky(cov); A = np.linalg.solve(L, K); b = np.linalg.solve(L, d)
    n = np.linalg.norm(A, axis=0)
    if fv is not None:
        W = 1e4/max(1, abs(v)/10); A = np.vstack([A, W*fv]); b = np.append(b, W*v)
    x, r = nnls(A/n, b); return r*r
def interval(K, d, cov, fv, thr, v0, span=1e4):
    g = lambda v: chimin(K, d, cov, fv, v)-thr
    # locate the minimiser over v from unconstrained fit
    L = np.linalg.cholesky(cov); A = np.linalg.solve(L, K); n = np.linalg.norm(A, axis=0)
    x, r = nnls(A/n, np.linalg.solve(L, d))
    if r*r > thr: return None
    c = fv@(x/n); out = []
    if g(v0) < 0: c = v0  # the feasible set is an interval, so any feasible start will do
    elif g(c) >= 0: return [np.nan, np.nan]
    for s in (-1, 1):
        h = 0.05*max(1, abs(c))
        while g(c+s*h) < 0 and h < span: h *= 2
        out.append(np.inf*s if h >= span else brentq(lambda q: g(c+s*q), 0, h, xtol=1e-3)*s+c)
    return out
if __name__ == '__main__':
    T = 20; sg = 0.1
    f = lambda e: np.exp(-(e-ME)**2/(2*sg**2)); df = lambda e: -(e-ME)/sg**2*f(e)
    truth = sum(w*f(E) for E, w in P)+b0*f(MV)-b1*df(MV); tpos = sum(w*f(E) for E, w in P)
    print('Gaussian weight at M_eta, sigma=0.1: truth', round(truth, 4), 'positive part', round(tpos, 4))
    thr = c2.ppf(0.95, T); print('95% chi2 threshold, dof', T, round(thr, 2))
    for rel in (1e-2, 1e-3, 1e-4, 1e-6):
        for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3):
            t, C, d, cov = data(T, rel, np.random.default_rng(seed))
            row = [f'rel={rel:g} seed={seed}']
            K, F = cols(t); row.append(f'all-positive chi2min={chimin(K, d, cov):.1f}')
            K, F = cols(t); K2 = -K; row.append(f'all-negative chi2min={chimin(K2, d, cov):.1f}')
            K, F = cols(t, MV); r = interval(K, d, cov, fvals(F, f, df), thr, truth)
            row.append('known ghost: '+(str(np.round(r, 3)) if r else 'excluded'))
            # upper bound on lightest positive state, known ghost
            e = [x for x in np.arange(0.16, 1.2, 0.01) if chimin(cols(t, MV, Emin=x)[0], d, cov) <= thr]
            row.append(f'lightest positive state <= {max(e):.2f}' if e else 'no E0')
            lo = hi = None; al = []
            for y in np.arange(0.02, 0.60, 0.01):
                K, F = cols(t, y)
                if chimin(K, d, cov) > thr: continue
                al.append(y); r = interval(K, d, cov, fvals(F, f, df), thr, truth)
                if r: lo = r[0] if lo is None else min(lo, r[0]); hi = r[1] if hi is None else max(hi, r[1])
            row.append(f'unknown ghost: E_g in [{min(al):.2f},{max(al):.2f}], [{lo:.3f},{hi:.3f}]' if al else 'one ghost excluded')
            print(' | '.join(row), flush=True)
