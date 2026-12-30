from pathlib import Path
import re,numpy as np
base=Path.home()/'Dropbox (Personal)/research/multigrid/wilson_specflow'
def logcheck(t):
    root=base/'702_3/EvalImNormSmall'/('702_U_smr_'+t)
    z=np.loadtxt(root/'eval_cmplx.final')
    i=np.flatnonzero((z[:,0]>1)&(z[:,0]<2)&(abs(z[:,1])<1e-8))
    best=(-1,'',[])
    for p in sorted(root.glob('slurm-*.out')):
        with p.open('rb') as f:
            f.seek(max(0,p.stat().st_size-8000000))
            text=f.read().decode(errors='ignore')
        blocks=text.split('Eigenvalues (first Nk sorted)')[1:]
        for block in reversed(blocks):
            if 'Ritz estimate for evec 0 =' not in block:continue
            lines=block.split('Ritz estimate for evec 0 =')[0]
            values=np.array([complex(float(a),float(b)) for a,b in re.findall(r'^\s*\(([-+.eE0-9]+),([-+.eE0-9]+)\)\s*$',lines,re.M)])
            est=dict(re.findall(r'Ritz estimate for evec (\d+) = ([-+.eE0-9]+)',block))
            if len(values):
                dist=abs(values[None,:]-(z[:,0]+1j*z[:,1])[:,None])
                n=sum(dist.min(1)<1e-6)
                if n>=best[0]:best=(n,p.name,[(j,dist[j].min(),est.get(str(dist[j].argmin()))) for j in i])
            break
    print(t,best)
for t in ['3.929167','3.933333','3.939583']:logcheck(t)
