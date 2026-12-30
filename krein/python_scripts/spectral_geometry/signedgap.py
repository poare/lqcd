from contour import *
def bound(z,a,b):
    x,y=z.real,z.imag
    r=abs(z)
    ans=min(a,b)-r
    m=(a+b)/2
    d=(a-b)/2
    ans=max(ans,m-max(abs(z+d),abs(z-d)))
    if y!=0:
        ans=max(ans,np.hypot(m,d*x/y)-np.hypot(r,d*r/y))
    return ans
def scan(t):
    b,gap,p,R,B,L=prepare(t)
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    E=f[f[:,0]==-b,1][1:]
    a0=np.floor(min(E[E>0])*1e4)/1e4-.0001
    b0=np.floor(-max(E[E<0])*1e4)/1e4-.0001
    x=np.round(sorted(p.roots(),key=abs)[0],8)
    for g in [min(a0,b0)-abs(x),bound(x,a0,b0)]:
        out=[]
        for r in [.0005,.001,.0015,.002,.0025,.003,.004,.005]:
            h,e=score(g+abs(x),p,R,B,L,x,r,1e-8)
            if h>e:out.append([r,h,e])
        print(t,a0,b0,g,out[:1])
if __name__=='__main__':
    for t in ['3.925000','3.927083']:scan(t)
