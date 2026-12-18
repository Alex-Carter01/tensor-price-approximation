import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools as it, numpy as np, pandas as pd, sys
from v1 import train as old
sites=set(range(8))
coords=dict(line=np.arange(8)[:,None],grid=np.array(list(it.product(range(2),range(4)))),cube=old.bits[:3,:8].T)
coords['cube']=np.array(list(it.product(range(2),repeat=3)))
def targets(group):
    if group=='pair':
        for name,p in [('equal',[.5]*4),('mixed',[.5,.3,.05,.005]),('reverse',[.005,.05,.3,.5])]:
            for m in old.orders:yield name,list(map(tuple,m)),p
    else:
        rng=np.random.default_rng(332)
        for pair in it.combinations(range(8),2):
            left=sorted(sites-set(pair))
            for rest in it.combinations(left[1:],2):
                a=(left[0],)+rest
                m=[a,tuple(sorted(set(left)-set(a))),pair]
                yield 'equal',m,[.5]*3
                yield 'mixed',m,rng.permutation([.5,.1,.01])
def tensor(m,p):
    y=np.ones(256)
    for j,(e,q) in enumerate(zip(m,p)):
        a,b=old.angles[j]
        if len(e)==2:
            y*=(old.rot(a)@np.diag(np.sqrt([1-q,q]))@old.rot(b).T)[tuple(old.bits[list(e)])]
        else:
            y*=sum(w*np.prod([old.rot(t)[old.bits[i],l] for t,i in zip([a,b,a+b],e)],axis=0) for l,w in enumerate(np.sqrt([1-q,q])))
    assert abs(y@y-1)<1e-12
    return y
def cuts(tree):
    return [set(range(i,i+2)) for i in range(0,8,2)]+[set(range(4))] if tree else [set(range(i)) for i in range(1,8)]
def features(m,p,y,r,tree):
    p=np.array(p)
    h=-p*np.log2(p)-(1-p)*np.log2(1-p)
    d={}
    for name,X in coords.items():
        lengths=np.array([sum(np.linalg.norm(X[i]-X[j]) for i,j in it.combinations(e,2))/(len(e)-1) for e in m])
        d[name]=lengths.sum()
        d['w'+name]=lengths@h
    B=np.array([[bool(c.intersection(e) and set(e)-c) for e in m] for c in cuts(tree)])
    tails=[]
    for c,mask in zip(cuts(tree),B):
        s=np.ones(1)
        for q in p[mask]:s=np.kron(s,[1-q,q])
        sv=np.linalg.svd(y.reshape([2]*8).transpose(sorted(c)+sorted(sites-c)).reshape(2**len(c),-1),compute_uv=False)
        assert np.allclose(sv**2,np.pad(np.sort(s)[::-1],(0,len(sv)-len(s))),atol=1e-12,rtol=1e-10)
        tails.append(sum(sorted(s,reverse=True)[r:]))
    ub=min(1-np.prod(1-p[~keep]) for keep in np.array(list(it.product([False,True],repeat=len(p)))) if 2**max(B@keep.astype(int))<=r)
    d.update(peak=B.sum(1).max(),volume=B.sum(),entropy=(B@h).sum(),lower=max(tails),tail_sum=sum(tails),drop=ub,profile=' '.join(map(str,B.sum(1))),tails=' '.join(map(str,tails)))
    assert ub+1e-12>=max(tails)
    return d
def trunc(x,r):
    u,s,v=np.linalg.svd(x,full_matrices=False)
    return u[:,:,:r],s[:,:r,None]*v[:,:r]
def svdfit(y,r,tree):
    n=len(y)
    x=y.copy()
    if not tree:
        z=np.ones((n,1,1))
        for _ in range(7):
            u,x=trunc(x.reshape(n,z.shape[2]*2,-1),r)
            z=(z@u.reshape(n,z.shape[2],-1)).reshape(n,-1,u.shape[2])
        return (z@x).reshape(n,-1)
    # Compress disjoint sibling blocks, then split the remaining matrix.
    x=x.reshape(n,4,4,4,4)
    bases=[]
    for i in range(1,5):
        a=x.swapaxes(i,1)
        u,b=trunc(a.reshape(n,4,-1),r)
        x=b.reshape(n,r,*a.shape[2:]).swapaxes(i,1)
        bases.append(u)
    u,b=trunc(x.reshape(n,r*r,-1),r)
    x=(u@b).reshape(x.shape)
    for i,u in enumerate(bases,1):
        a=x.swapaxes(i,1)
        x=(u@a.reshape(n,r,-1)).reshape(n,4,*a.shape[2:]).swapaxes(i,1)
    return x.reshape(n,-1)
def setup(n,r,seed,tree):
    gen=np.random.default_rng(seed)
    specs=([(2,2,r)]*4+[(r,r,r)]*2+[(r,r,1)]) if tree else [(a,2,b) for a,b in zip([1]+[r]*7,[r]*7+[1])]
    kids=[(-1,-1)]*4+[(0,1),(2,3),(4,5)] if tree else [(j-1,-1) for j in range(8)]
    w=[np.tile(gen.normal(size=(a*b,c))/(b*c)**.5,(n,1,1)) for a,b,c in specs]
    return w,kids
def cross(a,b):
    return (a[:,:,None,:,None]*b[:,None,:,None,:]).reshape(len(a),a.shape[1]*b.shape[1],-1)
def evaluate(w,kids,y,grad=False,solve=None):
    n=len(y)
    identity=np.broadcast_to(np.eye(2),(n,2,2))
    z=[];design=[]
    for j,(a,b) in enumerate(kids):
        L=z[a] if a>=0 else (identity if w[j].shape[1]==4 else np.ones((n,1,1)))
        R=z[b] if b>=0 else identity
        X=cross(L,R)
        design.append(X)
        z.append(X@w[j])
    residual=z[-1][:,:,0]-y
    loss=np.sum(residual**2,axis=1)
    if not grad and solve is None:return loss
    G=[None]*len(w);g=G.copy()
    G[-1]=residual[:,:,None] if grad else np.ones((n,1,1))
    for j in reversed(range(len(w))):
        a,b=kids[j]
        if solve is not None and j==solve:
            size=z[j].shape[1]
            start=(2*j if j<4 else (4*(j-4) if j<6 else 0)) if len(w)==7 else 0
            Y=y.reshape(n,2**start,size,-1).swapaxes(1,2).reshape(n,size,-1)
            w[j]=np.linalg.pinv(design[j],rcond=1e-6)@Y@np.linalg.pinv(G[j],rcond=1e-6).swapaxes(1,2)
            return
        if grad:g[j]=design[j].swapaxes(1,2)@G[j]
        if a<0:continue
        L=z[a];R=z[b] if b>=0 else identity
        if grad:
            H=(G[j]@w[j].swapaxes(1,2)).reshape(n,L.shape[1],R.shape[1],L.shape[2],R.shape[2])
            G[a]=np.einsum('nijkl,njl->nik',H,R)
            if b>=0:G[b]=np.einsum('nijkl,nik->njl',H,L)
        else:
            H=(G[j]@w[j].swapaxes(1,2)).reshape(n,-1,L.shape[2],R.shape[2])
            # For a right child, the sibling lies before the outside suffix.
            G[a]=np.einsum('nokl,njl->nojk' if len(w)==7 and j==5 else 'nokl,njl->njok',H,R).reshape(n,-1,L.shape[2])
            if b>=0:G[b]=np.einsum('nokl,nik->noil' if j==5 else 'nokl,nik->niol',H,L).reshape(n,-1,R.shape[2])
    return loss,g
def fit(y,r,seed,tree):
    w,k=setup(len(y),r,seed,tree)
    res={}
    if tree:
        M=[0]*7;V=M.copy()
        for t in range(400):
            loss,g=evaluate(w,k,y,True)
            if t in [0,50,200]:res['loss'+str(t)]=loss
            if t==0:
                for j in range(7):
                    d=w[j][0,0,0]
                    w[j][0,0,0]=d+1e-6
                    hi=evaluate(w,k,y)[0]
                    w[j][0,0,0]=d-1e-6
                    lo=evaluate(w,k,y)[0]
                    w[j][0,0,0]=d
                    assert abs((hi-lo)/4e-6-g[j][0,0,0])<1e-7
            for j,a in enumerate(g):
                M[j]=.9*M[j]+.1*a;V[j]=.999*V[j]+.001*a*a
                w[j]-=.03*M[j]/(1-.9**(t+1))/(np.sqrt(V[j]/(1-.999**(t+1)))+1e-8)
        res['loss400']=evaluate(w,k,y)
    else:res=old.train(y,r,seed)
    w,k=setup(len(y),r,seed,tree)
    prev=evaluate(w,k,y)
    assert np.allclose(prev,res['loss0'])
    for sweep in range(1,11):
        for j in list(range(len(w)))+list(reversed(range(len(w)-1))):
            saved=w[j]
            evaluate(w,k,y,solve=j)
            trial=evaluate(w,k,y)
            reject=trial>prev
            w[j][reject]=saved[reject]
            prev=np.minimum(trial,prev)
        cur=evaluate(w,k,y)
        assert (cur<prev+1e-7).all(),(sweep,max(cur-prev))
        prev=cur
        if sweep in (1,5,10):res['als'+str(sweep)]=cur
    return res
def run(group,r,tree):
    name=f'{group}_{r}_{tree}'
    rows=[];Y=[]
    for i,(cond,m,p) in enumerate(targets(group)):
        y=tensor(m,p);Y.append(y)
        rows.append(dict(id=i,group=group,r=r,tree=tree,cond=cond,edges=' '.join(''.join(map(str,e)) for e in m),p=' '.join(map(str,p)),**features(m,p,y,r,tree)))
    df=pd.DataFrame(rows)
    out=[]
    for start in range(0,len(Y),64):
        y=np.stack(Y[start:start+64])
        base=df.iloc[start:start+len(y)].assign(svd=np.sum((svdfit(y,r,tree)-y)**2,axis=1))
        for s in range(5):
            z=base.assign(seed=s,**fit(y,r,s,tree))
            for col in ['als10','loss400','svd']:assert (z[col]>=z.lower-1e-8).all()
            assert (z.svd<=z.tail_sum+1e-8).all()
            out.append(z)
        print(name,start,flush=True)
    pd.concat(out).to_csv(name+'.csv',index=False)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
