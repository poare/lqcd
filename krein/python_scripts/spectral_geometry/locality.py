from distance import stable,field,modes,sample
import numpy as np
def refine():
    t="3.929167"
    files,_=modes(t)
    files+=[sample(t)[0][3]]
    U,V=stable(files)
    phase=np.exp(-1j*np.angle(U[:,2].conj().T@U))
    X=list(map(field,files))
    phase/=np.sqrt([np.sum(abs(a)**2) for a in X])
    ip=np.zeros(5)
    for i in range(0,len(X[0]),4096):
        x,y,u=np.array([v[i:i+4096] for v in X],complex)*phase[:,None,None]
        v=(x+y)/2
        for j,A in enumerate([x-y,v,u-v,(u+v)/2,u]):
            ip[j]+=np.sum(np.sum(abs(A)**2,axis=1)**2)
    G=np.sqrt(5*ip/3)
    delta=2*np.sqrt(G[0]*G[1])
    err=2*np.sqrt(G[2]*G[3])+G[0]/4
    print(G,delta,err)
    return np.sqrt((.104**2+.114**2)/2-(delta/2)**2)-err,.111+err

from tube import *
def moments(files,C):
    X=list(map(field,files))
    ip=np.zeros(len(files))
    C=C/np.sqrt([np.sum(abs(a)**2) for a in X])[:,None]
    for i in range(0,len(X[0]),4096):
        x=np.array([v[i:i+4096] for v in X],complex)
        a=np.einsum('ji,jkl->ikl',C,x)
        ip+=np.sum(np.sum(abs(a)**2,axis=2)**2,axis=1)
    return np.sqrt(5*ip/3)
def calc():
    t='3.929167'
    peaks,ipr,dist,h=read(t)
    paths,m=sample(t)
    files,ev=modes(t)
    U,V=stable(files+paths)
    f=np.loadtxt(base/'702'/('U_smr_'+t)/'eval.dat')
    E=np.array([f[f[:,0]==-x,1][0] for x in m])
    b=m[3]
    e=E[3]
    H=V[:,2:]*(m-b)+U[:,2:]*E
    q=U[:,5]
    norm=np.linalg.norm
    l=np.sqrt(8*peaks/3)
    w=2/np.sqrt(3)
    maxgrad=min(np.array([.106,.116])+(l[:2]+l[2])*dist)
    mingrad=max(np.array([.104,.114])-(l[:2]+l[2])*dist)
    twins=U[:,:2].copy()
    twins*=np.exp(-1j*np.angle(q.conj().T@twins))
    mid=twins.mean(1)
    sep=norm(twins[:,0]-twins[:,1])
    err=(l[2]+l[:2].mean())*norm(mid-q)+w*sep**2/4
    maxgrad=min(maxgrad,.111+err)
    mingrad=max(mingrad,np.sqrt((.104**2+.114**2)/2-((l[0]+l[1])*sep/2)**2)-err)
    print(sep,norm(mid-q),err)
    print("gradient interval",mingrad,maxgrad)
    mingrad,maxgrad=refine()
    print(mingrad,maxgrad)
    d=.00148
    r=.09
    tau=1e-8
    for ids in [[0,1,3,5,6]]:
        X=U[:,2:][:,ids];Y=V[:,2:][:,ids];K=H[:,ids]
        degree=len(ids)-1
        C=np.linalg.inv(np.vander((m[ids]-b)/r,degree+1,increasing=True)).T/(q.conj()@X)[:,None]
        P=X@C
        residual=np.c_[K@C,np.zeros(len(q))]-r*np.c_[np.zeros(len(q)),Y@C]
        M=P.conj().T@residual
        coeff=np.array([sum(M[i,j] for i,j in np.ndindex(M.shape) if i+j==p) for p in range(2*degree+2)]).real
        lower=2*abs(coeff[2])-sum(abs(coeff))
        err=tau*abs(C).sum()
        dev=norm(P[:,1:],axis=0).sum()
        def rem(arr):return norm(arr-q[:,None]*(q.conj()@arr),axis=0).sum()
        rho=rem(residual)+err+d*(l[2]+w*dev)
        pert=d*maxgrad+d*d/6+2*d*l[2]*dev+w*d*dev**2+err*(1+dev)
        cost=pert+rho**2/(.1051-r-w*d)
        g=moments([paths[j] for j in ids],C)
        print(g)
        def real_bound(low,high):
            s=high
            dev1=norm(P[:,1:],axis=0)@s**np.arange(1,len(ids))
            rem1=norm(residual-q[:,None]*(q.conj()@residual),axis=0)@s**np.arange(len(ids)+1)
            eps1=tau*abs(C).sum(0)@s**np.arange(len(ids))
            rho1=rem1+eps1+d*(l[2]+w*dev1)
            x=np.sqrt(g[1:])@s**np.arange(1,len(g))
            last=-d*mingrad+d*d*(1+dev1)**2/6+d*(2*np.sqrt(g[0])*x+x*x)+eps1*(1+dev1)+rho1**2/(.1051-r*s-w*d)
            poly=coeff[0]+abs(coeff[1])*s+coeff[2]*low**2+abs(coeff[3:])@s**np.arange(3,len(coeff))
            return poly+last
        for steps in [32,128,1024]:
            print(steps,max(real_bound(j/steps,(j+1)/steps) for j in range(steps)))
        if ids==[0,1,3,5,6]:
            for d in [.00134,.00146,.00147,.00148]:
                print("outer",d,max(real_bound(j/128,(j+1)/128) for j in range(128)),max(real_bound(j/128,(j+1)/128) for j in range(64,128)))
            X=.5*dev+rho/(.1051-r/2-w*d)
            print("slope",X,-mingrad+2*l[2]*X+w*X**2+d*(1+X)**2/3)
            dl=.00134
            print("center",e-tau-dl*maxgrad-dl**2/6-(tau+dl*l[2])**2/(.1051-w*dl))
        print(ids,np.round([lower,err,dev,rem(residual),rho,pert,cost,lower-cost],10),coeff[:5])
if __name__=='__main__':calc()
