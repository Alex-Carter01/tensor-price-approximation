import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[k]='1'
import platform,sys,json,time,itertools,hashlib
import numpy as np, pandas as pd, sklearn, scipy
from scipy.special import log_softmax
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info

orders=list(itertools.permutations(range(6)))
indices=[np.arange(64).reshape([2]*6).transpose(o).ravel() for o in orders]
names=[''.join(map(str,o)) for o in orders]
scores=['entropy','weight','activation','fisher','kl_full','validation']
def center(x):
    return x-x.mean(-1,keepdims=True)
def split(y,s):
    a,t=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=s)
    u,v=train_test_split(a,test_size=.25,stratify=y[a],random_state=s+500)
    assert len(np.unique(np.r_[u,v,t]))==len(y)==len(u)+len(v)+len(t)
    return u,v,t
def tt(w,i,c):
    a=w[i]; left=np.ones((1,1)); count=0
    for _ in range(6):
        u,s,v=np.linalg.svd(a.reshape(2*left.shape[1],-1),full_matrices=False)
        r=min(c,len(s)); count+=u.shape[0]*r
        left=(left@u[:,:r].reshape(left.shape[1],2*r)).reshape(-1,r)
        a=s[:r,None]*v[:r]
    return (left@a)[i.argsort()],count+a.size
def entropy(w):
    h=0
    for k in range(1,7):
        p=np.linalg.svd(w.reshape(2**k,-1),compute_uv=False)**2
        p/=p.sum()
        h-=p@np.log2(p+1e-100)
    return h
def perf(z,y):
    return -log_softmax(z,axis=-1)[...,np.arange(len(y)),y].mean(-1),(z.argmax(-1)==y).mean(-1)
def fisher(p,d):
    return .5*(p*(d-(p*d).sum(-1,keepdims=True))**2).sum(-1).mean(-1)
def choose(a):
    return int(np.flatnonzero(a<=a.min()+1e-10)[0])
def run():
    start=time.perf_counter()
    X,Y=load_digits(return_X_y=True)
    frozen=[]; pending=[]; costs=[]
    for seed in range(147,157):
        train,val,test=split(Y,seed)
        mu=X[train].mean(0)
        x=(X[train]-mu)/16
        v=(X[val]-mu)/16
        y=Y[train]
        def timed(cap,label,fn,seed=seed):
            t=time.perf_counter(); out=fn()
            costs.append((seed,cap,label,time.perf_counter()-t))
            return out
        model=timed(0,'fit',lambda: LogisticRegression(max_iter=2000,tol=1e-8).fit(x,y))
        assert model.n_iter_.max()<2000
        w=center(model.coef_.T); b=center(model.intercept_)
        z=x@w+b; lp=log_softmax(z,axis=-1); p=np.exp(lp)
        proto=np.stack([x[y==j].mean(0) for j in range(10)],1)
        h=timed(0,'entropy',lambda:[entropy(proto[i]) for i in indices])
        for cap in [4,6,8]:
            a,n=zip(*timed(cap,'tt',lambda:[tt(w,i,cap) for i in indices]))
            assert len(set(n))==1
            a=np.stack(a)
            r=pd.DataFrame(dict(seed=seed,cap=cap,order=names,parameters=n[0]+10,entropy=h))
            dw=a-w
            r['weight']=timed(cap,'weight',lambda:(dw**2).sum((1,2))/(w*w).sum())
            d=timed(cap,'project',lambda:center(x@dw))
            r['activation']=timed(cap,'activation',lambda:(d*d).sum(-1).mean(-1))
            r['fisher']=timed(cap,'fisher',lambda:fisher(p,d))
            r['validation']=timed(cap,'validation',lambda:perf(v@a+b,Y[val])[0])
            for scale,col in [(1e-3,'kl_small'),(1.,'kl_full')]:
                r[col]=timed(cap,col,lambda:(p*(lp-log_softmax(z+scale*d,axis=-1))).sum(-1).mean(-1))
            for method in scores:
                j=choose(r[method].values)
                frozen.append((seed,cap,method,j,names[j]))
            pending.append((seed,cap,test,mu,w,b,a,r))
        print(seed,flush=True)
    decisions=pd.DataFrame(frozen,columns=['seed','cap','method','index','order'])
    decisions.to_csv('frozen.csv',index=False)
    digest=hashlib.sha256(open('frozen.csv','rb').read()).hexdigest()
    summaries=[]
    for seed,cap,test,mu,w,b,a,r in pending:
        xt=(X[test]-mu)/16
        loss,acc=perf(xt@w+b,Y[test])
        r['test_ce'],r['accuracy']=timed(cap,'test',lambda:perf(xt@a+b,Y[test]))
        r['delta']=r.test_ce-loss
        for method in scores+['uniform']:
            if method=='uniform':
                order='all'; ce=r.test_ce.mean(); ac=r.accuracy.mean(); rho=np.nan
            else:
                j=decisions.query('seed==@seed and cap==@cap and method==@method')['index'].item()
                order=names[j]; ce=r.test_ce[j]; ac=r.accuracy[j]
                rho=spearmanr(r[method].round(10),r.test_ce.round(10)).statistic
            summaries.append((seed,cap,method,order,loss,acc,ce,ac,ce-loss,rho))
    pd.concat([t[-1] for t in pending]).to_csv('cases.csv',index=False)
    s=pd.DataFrame(summaries,columns='seed cap method order dense_ce dense_acc ce accuracy delta rho'.split())
    s['minus_entropy']=s.delta-s.groupby(['seed','cap']).delta.transform('first')
    s.to_csv('selected.csv',index=False)
    pd.DataFrame(costs,columns=['seed','cap','stage','seconds']).to_csv('cost.csv',index=False)
    env=dict(platform=platform.platform(),python=sys.version,threads=[{k:v for k,v in info.items() if k!='filepath'} for info in threadpool_info()],
             versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn]},elapsed=time.perf_counter()-start,frozen_sha256=digest)
    with open('environment.json','w') as f:json.dump(env,f,indent=2)
    print(s.groupby(['cap','method'])[['dense_ce','dense_acc','delta','accuracy','rho','minus_entropy']].mean().to_string())
if __name__=='__main__':run()
