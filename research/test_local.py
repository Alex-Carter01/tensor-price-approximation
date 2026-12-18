from experiment import *
# Independently reconstruct each local linear map by evaluating unit coordinates.
def predict(w,k):
    if len(w)==8:return old.forward([a.reshape(1,a.shape[1]//2,-1) for a in w])[-1].ravel()
    a,b,c,d,e,f,g=[t[0] for t in w]
    return (np.kron(a,b)@e@g.reshape(e.shape[1],-1)@(np.kron(c,d)@f).T).ravel()
for tree in (0,1):
    for r in (2,4):
        w,k=setup(1,r,2,tree)
        y=tensor([(0,2,5),(1,3,6),(4,7)],[.5,.1,.01])[None,:]
        assert np.isclose(evaluate(w,k,y)[0],np.linalg.norm(predict(w,k)-y)**2)
        for j in range(len(w)):
            base=w[j]
            cols=[]
            for v in np.eye(base.size):
                w[j]=v.reshape(base.shape)
                cols.append(predict(w,k))
            w[j]=base
            A=np.stack(cols,axis=1)
            w0=np.linalg.lstsq(A,y.ravel(),rcond=1e-12)[0]
            evaluate(w,k,y,solve=j)
            assert np.linalg.norm(A@w0-predict(w,k))<1e-7,(tree,r,j)
            w[j]=base
print('All 30 core tests passed')
