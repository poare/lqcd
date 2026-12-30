"""Gram matrices of k-meson flavor states, polynomial in n.  State sigma: column index of meson i = row index of meson sigma(i).
For the adjoint, slot k is the external line: its column is fixed to u, its row to D (u != D)."""
import itertools, numpy as np
def cycles(p):
    lab=[-1]*len(p); c=0
    for i in range(len(p)):
        if lab[i]<0:
            j=i
            while lab[j]<0: lab[j]=c; j=p[j]
            c+=1
    return c,lab
def inv(p):
    q=[0]*len(p)
    for i,v in enumerate(p): q[v]=i
    return tuple(q)
mul=lambda a,b:tuple(a[b[i]] for i in range(len(a)))
def gram(k,n,adj=False):
    if not adj:
        P=list(itertools.permutations(range(k)))
        return P,np.array([[float(n)**cycles(mul(inv(a),b))[0] for b in P] for a in P])
    P=[p for p in itertools.permutations(range(k+1)) if p[k]!=k]
    def g(a,b):
        c,l=cycles(mul(inv(b),a)); return 0. if l[k]==l[inv(a)[k]] else float(n)**(c-2)
    return P,np.array([[g(a,b) for b in P] for a in P])
def sig(G):
    e=np.linalg.eigvalsh(G); return int((e>1e-9).sum()),int((e<-1e-9).sum()),int((abs(e)<=1e-9).sum())
def tensor_check(k,n,adj):
    P,G=gram(k,n,adj); T=[]
    for p in P:
        t=np.zeros((n,)*(2*k))       # indices row_0,col_0,row_1,col_1,...
        rng=itertools.product(range(n),repeat=2*k)
        for ix in rng:
            row=list(ix[0::2])+[1]; col=list(ix[1::2])+[0]
            m=len(p)
            if all(col[i]==row[p[i]] for i in range(m)): t[ix]=1
        T.append(t.ravel())
    T=np.array(T); assert np.allclose(T@T.T,G),(k,n,adj)
def csplit(k,n):
    P,G=gram(k,n,True); ix={p:i for i,p in enumerate(P)}; R=np.zeros_like(G)
    for p in P: R[ix[inv(p)],ix[p]]=1
    assert np.allclose(R@G,G@R); out=[]
    for c in (1,-1):
        w,U=np.linalg.eigh((np.eye(len(P))+c*R)/2); U=U[:,w>.5]; out.append(sig(U.T@G@U))
    return out
if __name__=="__main__":
    for k,n in ((2,2),(2,3),(3,2),(3,3)):
        for a in (False,True): tensor_check(k,n,a)
    print("Gram formula verified against explicit tensors, k=2,3, n=2,3")
    for k in (1,2,3,4): print("singlet k",k,"n=1/2",sig(gram(k,.5)[1]),"n=2",sig(gram(k,2)[1]))
    for k in (2,3,4): print("adjoint k",k,"(reversal +,-): n=1/2",csplit(k,.5),"n=1/4",csplit(k,.25),"n=2",csplit(k,2))
