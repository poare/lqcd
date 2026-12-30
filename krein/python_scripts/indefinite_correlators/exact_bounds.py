"""Exact-data tests (mpmath) of the bounds in NOTE.md.
Synthetic correlator S(t) = sum_j w_j e^{-E_j t} + (b0 + b1 t) e^{-M t}, lattice units.
S = minus the disconnected neutral pseudoscalar correlator, N_f=2 PQ ChPT, M_VV=0.15, M_SS=0.20, m0^2 N_f/3 = 0.12."""
import mpmath as mp
mp.mp.dps = 80
mpf = mp.mpf
MV, MS, D = mpf('0.15'), mpf('0.20'), mpf('0.12')
ME = mp.sqrt(MS**2 + D)
A = D*(MS**2-MV**2)/(ME**2-MV**2); Cc = -D*(ME**2-MS**2)/(ME**2-MV**2)**2; B = -Cc
# D(k)=A/(k^2+MV^2)^2+B/(k^2+MV^2)+Cc/(k^2+ME^2)
for k2 in (mpf('0.3'), mpf(2)):
    assert abs(A/(k2+MV**2)**2+B/(k2+MV**2)+Cc/(k2+ME**2) - D*(k2+MS**2)/((k2+MV**2)**2*(k2+ME**2))) < mpf(10)**-60
b0 = -(A/(4*MV**3)+B/(2*MV)); b1 = -A/(4*MV**2)
pos = [(ME, -Cc/(2*ME)), (mpf('0.7'), mpf('0.8')), (mpf('1.0'), mpf('0.9')), (mpf('1.4'), mpf('1.2'))] + [(mpf('1.4')+mpf(j)/5, mpf('0.5')) for j in range(1, 11)]
def corr(t, pos=pos): return sum(w*mp.exp(-E*t) for E, w in pos) + (b0+b1*t)*mp.exp(-MV*t)
lamM = mp.exp(-MV)
def G(z, pos=pos):  # int dmu/(z-lam); t lam^t = lam d/dlam lam^t -> dipole term b1*lamM/(z-lamM)^2
    return sum(w/(z-mp.exp(-E)) for E, w in pos) + b0/(z-lamM) + b1*lamM/(z-lamM)**2
def disc(m, z):
    """Value disc of int dnu/(z-lam) for nu>=0 with moments m[0..2q]. None if Hankel is not positive."""
    q = (len(m)-1)//2
    H = mp.matrix(q+1, q+1)
    for i in range(q+1):
        for j in range(q+1): H[i, j] = m[i+j]
    try: L = mp.cholesky(H)
    except ValueError: return None
    v = [z**j for j in range(q+1)]
    k = [sum(z**(j-1-i)*m[i] for i in range(j)) for j in range(q+1)]  # int lam^j/(z-lam) = z^j w - k_j
    def solve(x):
        y = []
        for i in range(q+1): y.append((x[i]-sum(L[i, l]*y[l] for l in range(i)))/L[i, i])
        return y
    a, c = solve(v), solve(k)
    K = sum(abs(x)**2 for x in a); bb = sum(mp.conj(x)*y for x, y in zip(a, c)); cc = sum(abs(x)**2 for x in c)
    w0 = (bb - mp.mpc(0, 1)/(2*mp.im(z)))/K
    r2 = abs(w0)**2 - cc/K
    return w0, mp.sqrt(r2) if r2 > 0 else mpf(0)
def filt(C, y): return [C[t+2]-2*y*C[t+1]+y*y*C[t] for t in range(len(C)-2)]
def disc_ghost(C, y, z):
    m = filt(C, y); m = m[:len(m)-(1-len(m) % 2)]
    d = disc(m, z)
    if d is None: return None
    w, r = d
    return (w+(z-2*y)*C[0]+C[1])/(z-y)**2, r/abs(z-y)**2
def topritz(m):
    q = (len(m)-1)//2; n = q if len(m) % 2 else q+1
    H0 = mp.matrix(n, n); H1 = mp.matrix(n, n)
    for i in range(n):
        for j in range(n): H0[i, j] = m[i+j]; H1[i, j] = m[i+j+1]
    L = mp.cholesky(H0); Li = L**-1
    e = mp.eigsy(Li*H1*Li.T, eigvals_only=True); return max(e)
if __name__ == '__main__':
    n5 = lambda x: mp.nstr(x, 5)
    print('eta mass', n5(ME), ' lam_pi', n5(lamM), ' b0,b1', n5(b0), n5(b1))
    for eps in ('0.1', '0.05'):
        z = mp.mpc(mp.exp(-ME), mpf(eps)); truth = -mp.im(G(z))/mp.pi
        zp = z; ptruth = -mp.im(sum(w/(z-mp.exp(-E)) for E, w in pos))/mp.pi
        print(f'\nCauchy smearing at lam=e^-Meta, width {eps}: exact density {n5(truth)}; pure positive part {n5(ptruth)}')
        print(' n+1 | negH | known ghost: interval | unknown ghost: interval, allowed E_ghost | positive-only problem halfwidth')
        for T in (7, 9, 11, 13):
            C = [corr(t) for t in range(T)]
            q = (T-1)//2; H = mp.matrix(q+1, q+1)
            for i in range(q+1):
                for j in range(q+1): H[i, j] = C[i+j]
            neg = sum(1 for e in mp.eigsy(H, eigvals_only=True) if e < 0)
            def iv(d): c, r = d; return (-mp.im(c)-r)/mp.pi, (-mp.im(c)+r)/mp.pi
            k = iv(disc_ghost(C, lamM, z))
            ys = [mpf(i)/4000 for i in range(1, 4000)] + [lamM + mpf(s)*mpf(10)**-j for s in (-1, 1) for j in range(4, 12)]
            lo = hi = None; al = []
            for y in ys:
                d = disc_ghost(C, y, z)
                if d is None: continue
                a, b = iv(d); al.append(y); lo = a if lo is None else min(lo, a); hi = b if hi is None else max(hi, b)
            Cp = [sum(w*mp.exp(-E*t) for E, w in pos) for t in range(T)]
            p = disc(Cp, z)
            seg = f'E in [{n5(-mp.log(max(al)))},{n5(-mp.log(min(al)))}] ({len(al)} pts)' if al else 'none'
            print(T, neg, '|', n5(k[0]), n5(k[1]), '|', n5(lo) if al else '-', n5(hi) if al else '-', seg, '|', n5(p[1]/mp.pi))
    print('\nupper bound on lightest state after filtering (T-lam_pi)^2, known ghost; and positive-part-only Ritz')
    for T in (5, 7, 9, 11):
        C = [corr(t) for t in range(T)]
        ys = [mpf(i)/2000 for i in range(1, 2000)]
        worst = None
        for y in ys:
            m = filt(C, y)
            try: x = topritz(m)
            except ValueError: continue
            if mp.im(x) != 0 or x <= 0: continue
            r = -mp.log(mp.re(x))
            worst = r if worst is None else max(worst, r)
        print(T, n5(-mp.log(topritz(filt(C, lamM)))), 'worst over unknown ghost', n5(worst) if worst else None)
