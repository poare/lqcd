"""Unmodelled second double pole at E=0.65 (strength r2=0.5): how often the one-ghost interval is silently wrong, and the
interval once the second ghost energy is also allowed (free delta and dipole at E=0.65)."""
from compare_and_break import *
print('=== two_ghosts ===')
r2 = .5; tr = truth+r2*(b0*f(.65)-b1*0.65/0.15*0.2*df(.65)); print('truth', round(tr, 4))
for rel in (1e-2, 1e-3, 1e-4):
    ok = wrong = excl = 0; W2 = []; in2 = 0; ex2 = 0
    for seed in range(40):
        t, C, d, cov = data(T, rel, np.random.default_rng(500+seed)); d = d+r2*g2(t)
        K, F = cols(t, MV); r = interval(K, d, cov, fvals(F, f, df), thr, tr)
        if r is None: excl += 1
        elif r[0] <= tr <= r[1]: ok += 1
        else: wrong += 1
        g = np.exp(-.65*t); K = np.column_stack([K, g, -g, t*g, -t*g]); F = F+[('d', .65, 1.), ('d', .65, -1.), ('p', .65, 1.), ('p', .65, -1.)]
        r = interval(K, d, cov, fvals(F, f, df), thr, tr)
        if r is None: ex2 += 1
        else: W2.append(r); in2 += r[0] <= tr <= r[1]
    print(f'rel={rel:g}: one-ghost class: covers {ok}, wrong but accepted {wrong}, excluded {excl} | two known ghosts: covers {in2}/40, excluded {ex2}, mean {np.mean(W2, 0).round(3)}', flush=True)
