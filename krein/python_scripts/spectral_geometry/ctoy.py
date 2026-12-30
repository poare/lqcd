import numpy as np
from contour import score,P
def check():
    rng=np.random.default_rng(39)
    counts=[0,0]
    for j in range(100):
        Q=np.linalg.qr(rng.normal(size=(8,8))+1j*rng.normal(size=(8,8)))[0]
        J=(Q*np.r_[np.ones(4),-np.ones(4)])@Q.conj().T
        v=Q[:,0]+Q[:,5]
        v/=np.linalg.norm(v)
        U0=np.linalg.qr(np.c_[v,Q[:,1:]])[0]
        H=(U0*np.r_[(-1)**j*.00025,rng.uniform(.5,2,7)])@U0.conj().T
        m=np.array([-.00625,0,.00625])
        rows=[np.linalg.eigh(H-z*J) for z in m]
        U=np.array([x[1][:,0] for x in rows]).T
        V=J@U
        B=np.linalg.inv(np.vander(m,3,increasing=True)).T/(U[:,1].conj()@U)[:,None]
        L=U@B
        R=np.c_[H@L,np.zeros(8)]-np.c_[np.zeros(8),V@B]
        S=L.conj().T@R
        p=P(np.array([sum(S[i,k] for i,k in np.ndindex(S.shape) if i+k==l) for l in range(6)]).real)
        for z in sorted(p.roots(),key=abs)[:2]:
            a,b=score(.499,p,R,B,L,z,.0002,1e-10)
            if a>b:
                assert sum(abs(np.linalg.eigvals(J@H)-z)<.0002)==1
                counts[j%2]+=1
    print(counts)
if __name__=='__main__':check()
