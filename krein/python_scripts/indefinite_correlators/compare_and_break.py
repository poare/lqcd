"""(1) compare the known-ghost bound with a method that ignores positivity (Hansen-Lupo-Tantalo functional) and with the
same noise on the positive part alone; (2) add an unmodelled second ghost (radial pion double pole at E=0.65);
(3) coverage over noise draws; (4) error in the assumed ghost energy."""
import numpy as np
from scipy.stats import chi2 as c2
import noisy_bounds as nb
from noisy_bounds import *
T = 20; sg = 0.1; thr = c2.ppf(0.95, T)
f = lambda e: np.exp(-(e-ME)**2/(2*sg**2)); df = lambda e: -(e-ME)/sg**2*f(e)
truth = sum(w*f(E) for E, w in P)+b0*f(MV)-b1*df(MV); tpos = sum(w*f(E) for E, w in P)
def hlt(d, cov, t, E0=0.1):
    e = np.linspace(E0, 12, 6000); de = e[1]-e[0]; k = np.exp(-np.outer(t, e))
    Am = k@k.T*de; bv = k@f(e)*de; A0 = (f(e)**2).sum()*de; best = None
    for l in 10.**np.arange(-14, 6, 0.25):
        g = np.linalg.lstsq(Am/A0+l*cov/d[0]**2, bv/A0, rcond=1e-15)[0]
        A = ((g@k-f(e))**2).sum()*de/A0; Bn = g@cov@g/d[0]**2
        if best is None or abs(np.log(A/Bn)) < best[0]: best = (abs(np.log(A/Bn)), g@d, np.sqrt(g@cov@g), A)
    return best[1:]
print('truth', round(truth, 4), 'positive part', round(tpos, 4))
print('--- (1),(3): 40 noise draws each')
for rel in (1e-2, 1e-3, 1e-4):
    cov_in = 0; W = []; Wp = []; H = []; nex = 0
    for seed in range(40):
        t, C, d, cov = data(T, rel, np.random.default_rng(100+seed))
        K, F = cols(t, MV); r = interval(K, d, cov, fvals(F, f, df), thr, truth)
        if r is None: nex += 1
        else: cov_in += r[0] <= truth <= r[1]; W.append(r)
        dp = d-(b0+b1*t)*np.exp(-MV*t); K, F = cols(t); r = interval(K, dp, cov, fvals(F, f, df), thr, tpos)
        if r: Wp.append(r)
        H.append(hlt(d, cov, t))
    H = np.array(H); W = np.array(W); Wp = np.array(Wp)
    print(f'rel={rel:g}: known ghost mean interval {W.mean(0).round(3)}, covers {cov_in}/40, excluded {nex} | same noise, positive part only, subtraction exact {Wp.mean(0).round(3)}'
          f' | HLT mean {H[:,0].mean():.3f}, quoted stat err {H[:,1].mean():.3f}, within 2 err of truth {int((abs(H[:,0]-truth)<2*H[:,1]).sum())}/40', flush=True)
print('--- (4) assumed ghost energy off by delta: chi2min of the known-ghost class')
for rel in (1e-2, 1e-3, 1e-4):
    t, C, d, cov = data(T, rel, np.random.default_rng(0))
    print(rel, [(dl, round(chimin(cols(t, MV+dl)[0], d, cov), 1)) for dl in (-.02, -.01, -.003, 0, .003, .01, .02)])
print('--- (2) unmodelled second double pole at E=0.65, strength r times the first')
g2 = lambda t: (b0+b1*t*0.65/0.15*0.2)*np.exp(-0.65*t)
for r2 in (0.05, 0.2, 0.5):
    tr = truth+r2*(b0*f(.65)-b1*0.65/0.15*0.2*df(.65))
    for rel in (1e-2, 1e-3, 1e-4):
        t, C, d, cov = data(T, rel, np.random.default_rng(1)); d = d+r2*g2(t)
        K, F = cols(t, MV); c = chimin(K, d, cov); r = interval(K, d, cov, fvals(F, f, df), thr, truth)
        e = [x for x in np.arange(0.16, 1.2, 0.01) if chimin(cols(t, MV, Emin=x)[0], d, cov) <= thr]
        print(f'r={r2} rel={rel:g}: chi2min={c:.1f}', 'interval '+str(np.round(r, 3)) if r else 'one-ghost class excluded', f'truth {tr:.3f}', f'lightest <= {max(e):.2f}' if e else '')
