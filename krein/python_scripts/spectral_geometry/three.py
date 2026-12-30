from overlap import field
from scalar import base
import numpy as np
def run():
    root=base/'702/U_smr_3.929167'
    m=np.array([1.4,1.40625,1.4125])
    files=[field(root/f'evecfield_{-x:.6f}_0') for x in m]
    f=np.loadtxt(root/'eval.dat')
    e=np.array([f[f[:,0]==-x,1][0] for x in m])
    b=m[1];r=.08125
    J=np.repeat([1.,-1.],6)
    def chunk():
        for i in range(0,len(files[0]),4096):
            yield np.array([x[i:i+4096] for x in files],complex)
    norm=np.sqrt(sum(np.sum(abs(X)**2,axis=(1,2)) for X in chunk()))
    overlap=sum(np.sum(X*X[1].conj(),axis=(1,2)) for X in chunk())/norm/norm[1]
    C=np.linalg.inv(np.vander((m-b)/r,3,increasing=True)).T/overlap[:,None]
    C[:,0]=[0,1,0]
    p=np.zeros(6,complex);v2=np.zeros(3);r2=np.zeros(4)
    ipr=np.zeros(3);peak=0.
    projection=sum(np.sum((X/norm[:,None,None])*(e[:,None,None]+(m-b)[:,None,None]*J)*X[1].conj()/norm[1],axis=(1,2)) for X in chunk())
    chiral=sum(np.sum(X*J*X[1].conj(),axis=(1,2)) for X in chunk())/norm/norm[1]
    cR=np.r_[projection@C,0]-r*np.r_[0,chiral@C]
    for X in chunk():
        U=X/norm[:,None,None]
        L=np.einsum('ji,jkl->ikl',C,U)
        R=np.zeros((4,*U.shape[1:]),complex)
        R[:3]=np.einsum('ji,jkl->ikl',C,U*(e[:,None,None]+(m-b)[:,None,None]*J))
        R[1:]-=r*L*J
        W=np.einsum('ikl,jkl->ij',L.conj(),R)
        for i in range(3):p[i:i+4]+=W[i]
        R-=cR[:,None,None]*U[1]
        r2+=np.sum(abs(R)**2,axis=(1,2))
        prob=np.sum(abs(L)**2,axis=2)
        peak=max(peak,max(prob[0]))
        v2+=np.sum(prob,axis=1)
        ipr+=np.sum(prob**2,axis=1)
    G=(5*ipr/3)**.25
    print(p.real,abs(p[3:].real).sum(),np.sqrt(v2[1:]).sum(),np.sqrt(r2[1:]).sum(),G[0],sum(G[1:]),abs(C[:,1:]).sum(),np.sqrt(8*peak/3))

    assert .00015240<p[0].real<.00015242 and abs(p[1].real)<.000022 and p[2].real<-.000575
    assert abs(p[3:].real).sum()<.000007 and abs(C[:,1:]).sum()<352
    assert np.sqrt(v2[1:]).sum()<.120 and np.sqrt(r2[1:]).sum()<.00094
    assert G[0]<.389 and sum(G[1:])<.030 and np.sqrt(8*peak/3)<.312
    print('decomp',np.sqrt(r2),np.sqrt(v2),G,abs(C).sum(0))
if __name__=='__main__':run()
