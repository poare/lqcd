from response import kernels
import numpy as np
rng=np.random.default_rng(44)
for side in [-1.,1.]:
    worst=0
    for i in range(50):
        J=np.diag([1,-1,1,-1])
        H=np.array([[1+side*.01,1,0,0],[1,1+side*.01,0,0],[0,0,2,0],[0,0,0,4]],complex)
        X=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        H+=.0002*(X+X.conj().T)
        V=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4))
        V=(V+V.conj().T)/2
        z,U=np.linalg.eig(J@H)
        idx=np.argsort(abs(z))[:2]
        A,B=kernels(U[:,idx],J@U[:,idx],z[idx])
        def f(t):
            z=np.array(sorted(np.linalg.eigvals(J@(H+t*V)),key=abs)[:2])
            return np.array([((z[1]-z[0])/2)**2,z.mean()]).real
        d=1e-5
        worst=max(worst,np.max(abs((f(d)-f(-d))/(2*d)-[np.trace(A@V),np.trace(B@V)])))
    print(side,worst)
