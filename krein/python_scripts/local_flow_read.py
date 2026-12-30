"""Local curves from Example_hw_local_flow logs.  Usage: python3 local_flow_read.py <log> [<log> ...]
Prints, per log, mass and region, the hermiticity error of the block and the three local levels nearest zero.
Regions, by position in the driver's site list: 'defect' 0, 'lump' 1, 'spike' 2, and 'block' 0,3..9 when 10 sites were run."""
import re, sys
import numpy as np

def read(log):
    g = {}
    for line in open(log):
        if 'LOCG' in line:
            m, a, b, re_, im = line.split('LOCG')[1].split()
            g.setdefault(float(m), {})[int(a), int(b)] = float(re_) + 1j*float(im)
    out = {}
    for m, d in g.items():
        n = max(max(k) for k in d) + 1
        if len(d) != n*n:
            print(f'# {log} M={m}: incomplete, skipped'); continue
        G = np.zeros((n, n), complex)
        for (a, b), z in d.items(): G[a, b] = z
        out[m] = G
    return out

def levels(G, sites):
    i = np.array([12*s + k for s in sites for k in range(12)])
    B = G[np.ix_(i, i)]
    err = np.linalg.norm(B - B.conj().T)/np.linalg.norm(B)
    mu = 1/np.linalg.eigvalsh((B + B.conj().T)/2)
    return err, mu[np.argsort(abs(mu))]

if __name__ == '__main__':
    print('# log M region herm_err mu1 mu2 mu3')
    for log in sys.argv[1:]:
        md = re.search(r'U_smr_([\d.]+\d)', log)
        for m, G in sorted(read(log).items()):
            n = G.shape[0]//12
            reg = {k: [s] for s, k in enumerate(('defect', 'lump', 'spike')) if s < n}
            if n == 10: reg['block'] = [0] + list(range(3, 10))
            for k, s in reg.items():
                e, mu = levels(G, s)
                print(md.group(1) if md else log, m, k, f'{e:.1e}', *(f'{v:.5f}' for v in mu[:3]))
