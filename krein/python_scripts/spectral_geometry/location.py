from distance import sample, modes, field, stable
import numpy as np
t='3.929167'
files,_=modes(t)
files+=sample(t)[0][2:5]
U,_=stable(files)
alpha=U[:,3].conj().T@U
X=list(map(field,files))
scale=1/np.sqrt([np.sum(abs(v)**2) for v in X])
res=np.zeros(5)
for i in range(0,len(X[0]),4096):
    x,y,l,u,r=np.array([v[i:i+4096] for v in X],complex)*scale[:,None,None]
    x*=np.exp(-1j*np.angle(alpha[0]))
    y*=np.exp(-1j*np.angle(alpha[1]))
    v=6.5*(r/alpha[4]-l/alpha[2])
    for j,c in enumerate([v-(y-x),u-(x+y)/2,y-x,u,(x+y)/2]):
        res[j]+=np.sum(np.sum(abs(c)**2,axis=1)**2)
print((5*res/3)**.25)
assert np.all((5*res/3)**.25 < [.00083,.00101,.028,.389,.388])
from threeexact import *
spread=2*F('.028')*F('.388')
diff=2*F('.00101')*F('.389')+F('.028')**2/4
eps=2*F('.389')*F('.00083')+2*F('.00101')*F('.028')
sl=((F('.114')**2-F('.106')**2)/2-diff*spread)/hi-eps
sh=((F('.116')**2-F('.104')**2)/2+diff*spread)/lo+eps
assert upper(F('.25'),F('.5'),dl)[1]<0
print(float(sl),float(sh))
def step(t):
    gap=g-r*t-w*D
    R=rho(t,D)
    Rp=F('.00094')+tau*352+w*D*X
    f=F('.000007')*3*t*t+D*2*t*(2*b*F('.002')+G*G)
    f+=D*D/3*X*(1+X*t)+tau*352*(1+X*t)+err(t)*X
    f+=2*R*Rp/gap+r*R*R/gap**2
    a=(-F('.000022')-D*sh-f)/F('.00115')
    y=-F('.000021')-dl*sl+f
    h=y/(F('.001154') if y<0 else F('.00115'))
    print(float(t),float(f),float(a),float(h),float(F('1.40625')+r*a),float(F('1.40625')+r*h))
    return a,h
a,h=step(F('.25'))
assert a>F('-.07') and h<F('.07')
a,h=step(F('.07'))
assert F('1.40193')<F('1.40625')+r*a and F('1.40625')+r*h<F('1.40550')
