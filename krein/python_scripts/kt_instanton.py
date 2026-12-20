"""Planted-instanton SU(3) gauge fields on a periodic 4D lattice, written as NERSC 4D_SU3_GAUGE_3x3 files that
Grid's NerscIO reads (hub: projects/krein/notes/krein-topology/10-planted-instantons.md).

Construction: each lump is a BPST instanton (s = +1, 't Hooft symbol eta) or anti-instanton (s = -1, eta-bar)
in regular gauge, path-ordered along each link, then taken to singular gauge by an exact lattice gauge
transformation at the sites (see single_instanton), so its links go to 1 far from the center while its
plaquettes stay smooth everywhere. Lumps are combined by multiplying links (product ansatz), embedded in the
upper-left SU(2) of SU(3). Centers must sit off sites (half-integer coordinates), where g is undefined.
Not exact lattice solutions, and periodicity is violated by O(rho^2/(L/2)^3) at the half-box cut: a short
Wilson flow (Grid, on the cluster) smooths both. Which s gives Q = +1 in Grid's sign convention is read from
Grid's own charge after that flow; the clover Q printed here is a cross-check.

Usage:
  python3 kt_instanton.py validate <nersc 3x3 file>        reader/stats/checksum against a Grid-written header
  python3 kt_instanton.py make <out> <L,L,L,T> <spec> ...   spec = s:x,y,z,t:rho, s = +1 or -1
     e.g. make II.nersc 16,16,16,32 +1:8.5,8.5,8.5,8.5:3 +1:8.5,8.5,8.5,24.5:3
  Array index order throughout is [t, z, y, x, mu, a, b]; coordinates are given as (x, y, z, t).
"""
import numpy as np, sys, time

SIG = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]], dtype=complex)


def thooft(sym):
    """eta_{a mu nu} (sym=+1) or eta-bar (sym=-1), mu,nu in 0..3 with 3 = time."""
    e = np.zeros((3, 4, 4))
    for a in range(3):
        for m in range(3):
            for n in range(3):
                e[a, m, n] = np.sign(np.linalg.det(np.eye(3)[[a, m, n]])) if len({a, m, n}) == 3 else 0
        e[a, a, 3] = sym
        e[a, 3, a] = -sym
    return e


def coords(dims):
    L = dims  # (x, y, z, t)
    t, z, y, x = np.meshgrid(*[np.arange(n, dtype=float) for n in (L[3], L[2], L[1], L[0])], indexing='ij')
    return np.stack([x, y, z, t], axis=-1)  # [t,z,y,x,mu]


def minimage(d, dims):
    L = np.array(dims, dtype=float)
    return (d + L / 2) % L - L / 2


def su2_exp(a):
    """exp(i a.sigma/2) for a[..., 3]; closed form."""
    th = np.linalg.norm(a, axis=-1)
    n = a / np.where(th > 0, th, 1)[..., None]
    c = np.cos(th / 2)[..., None, None]; s = np.sin(th / 2)[..., None, None]
    ns = np.einsum('...a,aij->...ij', n, SIG)
    return c * np.eye(2) + 1j * s * ns


def single_instanton(dims, c, rho, sym, nseg=8):
    """SU(2) links [t,z,y,x,mu,2,2] of one BPST (anti-)instanton of size rho centered at c = (x,y,z,t).
    Regular-gauge potential A^a_mu(y) = 2 eta_{a mu nu} y_nu / (y^2 + rho^2) (eta for sym = +1, eta-bar for -1),
    path-ordered along each link with nseg midpoint segments, then an exact lattice gauge transformation at the
    two end sites, g(y) = (y_4 + i s y.sigma)/|y|, which takes it to singular gauge (links -> 1 far from c).
    The orientation of g (sign of the vector part, sigma or its conjugate) is chosen as the one that makes the far
    links closest to 1. Coordinates y are the minimum-image
    position of the link's start relative to c, continued along the link, so the transformation is exact on
    every link including those crossing the half-box cut."""
    X = coords(dims)
    eta = thooft(sym)
    y0 = minimage(X - np.array(c, dtype=float), dims)
    best = None
    SIGC = SIG.conj()                                # (sigma_1, -sigma_2, sigma_3): the other quaternion orientation
    for s, S in ((+1, SIG), (-1, SIG), (+1, SIGC), (-1, SIGC)):
        U = np.empty(X.shape[:4] + (4, 2, 2), dtype=complex)
        for mu in range(4):
            e = np.zeros(4); e[mu] = 1
            L = np.broadcast_to(np.eye(2, dtype=complex), X.shape[:4] + (2, 2)).copy()
            for k in range(nseg):
                y = y0 + (k + 0.5) / nseg * e
                A = -2 * np.einsum('av,...v->...a', eta[:, mu, :], y) / ((y**2).sum(-1) + rho**2)[..., None]   # sign fixed by self-duality with U = exp(+i A.sigma/2)
                L = L @ su2_exp(A / nseg)
            g = lambda yy: (yy[..., 3, None, None] * np.eye(2) + 1j * s * np.einsum('...i,ijk->...jk', yy[..., :3], S)) \
                / np.linalg.norm(yy, axis=-1)[..., None, None]
            g0, g1 = g(y0), g(y0 + e)
            U[..., mu, :, :] = g0 @ L @ np.conj(np.swapaxes(g1, -1, -2))
        far = (y0**2).sum(-1) > (min(dims) / 2 - 1)**2
        dev = np.abs(U[far] - np.eye(2)).max()
        if best is None or dev < best[0]:
            best = (dev, U)
    return best[1], best[0]


def planted(dims, specs):
    """Product ansatz: U = prod_i U_i over the lumps, each embedded in the upper-left SU(2) of SU(3)."""
    X = coords(dims)
    U = np.zeros(X.shape[:4] + (4, 3, 3), dtype=complex); U[..., :, :, :] = np.eye(3)
    devs = []
    for sym, c, rho in specs:
        Ui, dev = single_instanton(dims, c, rho, sym)
        devs.append(dev)
        V = np.zeros_like(U); V[..., :2, :2] = Ui; V[..., 2, 2] = 1
        U = U @ V
    return U, devs


def plaquette_field(U):
    """Re tr P_{mu nu}(x) / 3 for mu<nu, shape [6, t,z,y,x]."""
    out = []
    ax = {0: 3, 1: 2, 2: 1, 3: 0}  # mu -> array axis
    for m in range(4):
        for n in range(m + 1, 4):
            Um = U[..., m, :, :]; Un = U[..., n, :, :]
            Un_m = np.roll(Un, -1, axis=ax[m]); Um_n = np.roll(Um, -1, axis=ax[n])
            P = Um @ Un_m @ np.conj(np.swapaxes(Um_n, -1, -2)) @ np.conj(np.swapaxes(Un, -1, -2))
            out.append(np.trace(P, axis1=-2, axis2=-1).real / 3)
    return np.array(out)


def clover_q(U):
    """Clover topological charge density, q = 1/(32 pi^2) eps F F with F the clover average (Grid's 1x1 normalization)."""
    ax = {0: 3, 1: 2, 2: 1, 3: 0}
    dag = lambda M: np.conj(np.swapaxes(M, -1, -2))
    sh = lambda M, mu, s: np.roll(M, -s, axis=ax[mu])
    F = {}
    for m in range(4):
        for n in range(m + 1, 4):
            Um, Un = U[..., m, :, :], U[..., n, :, :]
            Q = (Um @ sh(Un, m, 1) @ dag(sh(Um, n, 1)) @ dag(Un)
                 + Un @ dag(sh(sh(Um, n, 1), m, -1)) @ dag(sh(Un, m, -1)) @ sh(Um, m, -1)
                 + dag(sh(Um, m, -1)) @ dag(sh(sh(Un, m, -1), n, -1)) @ sh(sh(Um, m, -1), n, -1) @ sh(Un, n, -1)
                 + dag(sh(Un, n, -1)) @ sh(Um, n, -1) @ sh(sh(Un, n, -1), m, 1) @ dag(Um))
            Fmn = (Q - dag(Q)) / 8.0                 # (Q - Q^dag)/(2i) * i / 4 ; anti-Hermitian, = i F a^2
            Fmn = Fmn - np.trace(Fmn, axis1=-2, axis2=-1)[..., None, None] * np.eye(3) / 3
            F[(m, n)] = Fmn
    tr = lambda A, B: np.trace(A @ B, axis1=-2, axis2=-1).real
    # eps F F = 8 (F01 F23 - F02 F13 + F03 F12) with F = -i Fmn
    q = -(tr(F[(0, 1)], F[(2, 3)]) - tr(F[(0, 2)], F[(1, 3)]) + tr(F[(0, 3)], F[(1, 2)])) * 8 / (32 * np.pi**2)
    return q


def stats(U):
    plaq = plaquette_field(U).mean()
    ltr = np.trace(U, axis1=-2, axis2=-1).real.mean() / 3
    return plaq, ltr


def checksum(U):
    """NERSC checksum as Grid computes it: sum of uint32 words of the host (little-endian) float64 data."""
    b = np.ascontiguousarray(U.astype('<c16')).view('<u4')
    return int(b.sum(dtype=np.uint64)) & 0xffffffff


def read_nersc(file):
    raw = open(file, 'rb').read()
    end = raw.index(b'END_HEADER\n') + len(b'END_HEADER\n')
    hdr = dict(l.split('=', 1) for l in raw[:end].decode().splitlines() if '=' in l)
    hdr = {k.strip(): v.strip() for k, v in hdr.items()}
    dims = [int(hdr[f'DIMENSION_{i}']) for i in (1, 2, 3, 4)]
    assert hdr['DATATYPE'] == '4D_SU3_GAUGE_3x3' and hdr['FLOATING_POINT'] == 'IEEE64BIG'
    U = np.frombuffer(raw[end:], dtype='>c16').reshape(dims[3], dims[2], dims[1], dims[0], 4, 3, 3)
    return U.astype(complex), hdr


def write_nersc(file, U, label='planted instantons'):
    T, Z, Y, X = U.shape[:4]
    plaq, ltr = stats(U)
    cs = checksum(U)
    hdr = ['BEGIN_HEADER', 'HDR_VERSION = 1.0', 'DATATYPE = 4D_SU3_GAUGE_3x3', 'STORAGE_FORMAT = ',
           f'DIMENSION_1 = {X}', f'DIMENSION_2 = {Y}', f'DIMENSION_3 = {Z}', f'DIMENSION_4 = {T}',
           f'LINK_TRACE = {ltr:.10g}', f'PLAQUETTE  = {plaq:.10g}'] + [f'BOUNDARY_{i} = PERIODIC' for i in (1, 2, 3, 4)] + \
          [f'CHECKSUM = {cs:8x}', 'SCIDAC_CHECKSUMA = 0', 'SCIDAC_CHECKSUMB = 0', 'ENSEMBLE_ID = krein', f'ENSEMBLE_LABEL = {label}',
           'SEQUENCE_NUMBER = 0', 'CREATOR = kt_instanton.py', 'CREATOR_HARDWARE = python',
           f'CREATION_DATE = {time.strftime("%a %b %d %H:%M:%S %Y")}', f'ARCHIVE_DATE = {time.strftime("%a %b %d %H:%M:%S %Y")}',
           'FLOATING_POINT = IEEE64BIG', 'END_HEADER']
    with open(file, 'wb') as f:
        f.write(('\n'.join(hdr) + '\n').encode())
        f.write(np.ascontiguousarray(U.astype('>c16')).tobytes())
    return plaq, ltr, cs


def unitarity(U):
    return np.abs(U @ np.conj(np.swapaxes(U, -1, -2)) - np.eye(3)).max()


if __name__ == '__main__':
    if sys.argv[1] == 'validate':
        U, hdr = read_nersc(sys.argv[2])
        plaq, ltr = stats(U)
        print(f'header plaq {hdr["PLAQUETTE"]} link_trace {hdr["LINK_TRACE"]} checksum {hdr["CHECKSUM"]}')
        print(f'computed plaq {plaq:.10g} link_trace {ltr:.10g} checksum {checksum(U):x}')
    elif sys.argv[1] == 'make':
        out, dims = sys.argv[2], [int(v) for v in sys.argv[3].split(',')]
        specs = [s.split(':') for s in sys.argv[4:]]
        U, devs = planted(dims, [(int(s_), [float(v) for v in c.split(',')], float(r)) for s_, c, r in specs])
        print('max |U - 1| on links at distance > L/2 - 1 from each center: ' + ' '.join(f'{d:.3f}' for d in devs))
        q = clover_q(U)
        plaq, ltr, cs = write_nersc(out, U)
        print(f'wrote {out}: dims {dims}, plaq {plaq:.8f}, link_trace {ltr:.8f}, checksum {cs:x}, unitarity {unitarity(U):.1e}')
        print(f'clover Q {q.sum():+.4f}, sum|q| {np.abs(q).sum():.4f}, action density max {(1 - plaquette_field(U)).sum(0).max():.4f}')
        for s, c, r in specs:
            cc = [float(v) for v in c.split(',')]
            X = coords(dims); d2 = (minimage(X - np.array(cc), dims)**2).sum(-1)
            print(f'   lump {s} at {cc} rho {r}: Q within r<=rho {q[d2 <= float(r)**2].sum():+.3f}, within r<=2 rho {q[d2 <= 4 * float(r)**2].sum():+.3f}')
