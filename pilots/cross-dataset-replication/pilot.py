"""Adapted from Carter's direct TT digits pilot."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
import itertools, sys, platform, json, hashlib
import numpy as np, pandas as pd, scipy, sklearn
from scipy.special import log_softmax
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info

methods='entropy weight activation fisher kl validation'.split()
keys='dataset layout seed cap'.split()
def center(x):
    return x-x.mean(-1,keepdims=True)
def logits(a):
    if a.shape[-1]==1:
        return np.concatenate([-a/2,a/2],axis=-1)
    return center(a)
def split(y,s):
    a,t=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=s)
    u,v=train_test_split(a,test_size=.25,stratify=y[a],random_state=s+500)
    assert len(np.unique(np.r_[u,v,t]))==len(y)==len(u)+len(v)+len(t)
    return u,v,t
def tt(w,i,caps):
    a=w[i]; left=np.ones((1,1)); count=0
    for c in caps:
        u,s,v=np.linalg.svd(a.reshape(2*left.shape[1],-1),full_matrices=False)
        r=min(c,len(s)); count+=u.shape[0]*r
        left=(left@u[:,:r].reshape(left.shape[1],2*r)).reshape(-1,r)
        a=s[:r,None]*v[:r]
    return (left@a)[i.argsort()],count+a.size
def entropy(w,m):
    h=0
    for k in range(1,m+1):
        p=np.linalg.svd(w.reshape(2**k,-1),compute_uv=False)**2
        p/=p.sum()
        h-=p@np.log2(p+1e-100)
    return h
def perf(z,y):
    return -log_softmax(z,axis=-1)[...,np.arange(len(y)),y].mean(-1),(z.argmax(-1)==y).mean(-1)
def choose(a):
    return int(np.flatnonzero(a<=a.min()+1e-10)[0])
def run():
    pending=[]; frozen=[]
    for ds in ['wine','breast_cancer','digits']:
        X,Y=getattr(datasets,'load_'+ds)(return_X_y=True)
        f=X.shape[1]; m=(f-1).bit_length(); anchor=ds=='digits'
        orders=list(itertools.permutations(range(m)))
        idx=[np.arange(2**m).reshape([2]*m).transpose(o).ravel() for o in orders]
        for seed in range(147,157):
            u,v,t=split(Y,seed)
            A=(X-X[u].mean(0))/(16 if anchor else X[u].std(0))
            model=LogisticRegression(max_iter=2000,tol=1e-8).fit(A[u],Y[u])
            assert model.n_iter_.max()<2000
            W=model.coef_.T; b=model.intercept_
            if W.shape[1]>1:
                W=center(W); b=center(b)
            z=logits(A[u]@W+b); lp=log_softmax(z,axis=-1); p=np.exp(lp)
            assert np.allclose(p,model.predict_proba(A[u]))
            for layout in ([0] if anchor else [0,21,22,23]):
                perm=np.arange(f) if not layout else np.random.default_rng(layout).permutation(f)
                x=A[:,perm]
                pad=lambda a:np.pad(a,((0,2**m-f),(0,0)))
                w=pad(W[perm])
                proto=pad(np.stack([x[u][Y[u]==j].mean(0) for j in model.classes_],1))
                h=[entropy(proto[i],m) for i in idx]
                for cap in ([4,6] if anchor else [1,2]):
                    caps=[cap]*m if anchor else [cap]*2+[1]*(m-2)
                    aa,n=zip(*(tt(w,i,caps) for i in idx))
                    a=np.stack(aa)[:,:f,:]
                    assert len(set(n))==1 and n[0]<W.size
                    row=dict(zip(keys,[ds,layout,seed,cap]))
                    r=pd.DataFrame(dict(**row,parameters=n[0]+b.size,order=['o'+''.join(map(str,o)) for o in orders],entropy=h))
                    dw=a-W[perm]
                    r['weight']=(dw**2).sum((1,2))/(W**2).sum()
                    d=logits(x[u]@dw)
                    r['activation']=(d*d).sum(-1).mean(-1)
                    r['fisher']=.5*(p*(d-(p*d).sum(-1,keepdims=True))**2).sum(-1).mean(-1)
                    r['kl']=(p*(lp-log_softmax(z+d,axis=-1))).sum(-1).mean(-1)
                    r['validation']=perf(logits(x[v]@a+b),Y[v])[0]
                    choices={s:choose(r[s].values) for s in methods}
                    frozen.extend(dict(**row,method=s,order=r.order[i]) for s,i in choices.items())
                    pending.append((row,r,choices,x[t],Y[t],W[perm],b,a))
        print(ds,flush=True)
    pd.DataFrame(frozen).to_csv('frozen.csv',index=False)
    records=[]
    for row,r,choices,x,y,w,b,a in pending:
        loss,acc=perf(logits(x@w+b),y)
        r['ce'],r['accuracy']=perf(logits(x@a+b),y)
        for s in methods+['uniform']:
            i=choices.get(s)
            ce,ac=r[['ce','accuracy']].mean() if i is None else (r.ce[i],r.accuracy[i])
            records.append(dict(**row,method=s,order='all' if i is None else r.order[i],
                dense_ce=loss,dense_acc=acc,ce=ce,accuracy=ac,delta=ce-loss,gap=ce-r.ce[choices['entropy']]))
    pd.concat([item[1] for item in pending]).to_csv('cases.csv',index=False)
    pd.DataFrame(records).to_csv('selected.csv',index=False)
    env=dict(platform=platform.platform(),python=sys.version,threads=[(t['internal_api'],t['num_threads']) for t in threadpool_info()],
        versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn]},
        frozen_sha256=hashlib.sha256(open('frozen.csv','rb').read()).hexdigest())
    with open('environment.json','w') as out: json.dump(env,out,indent=2)
if __name__=='__main__': run()
