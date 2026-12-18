import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[key]='1'
import sys,time,platform,json,hashlib
import numpy as np, pandas as pd, scipy, sklearn, reportlab
from scipy.special import log_softmax
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_info
eye=np.eye(10)
def prob(x,w):
    z=x@w
    q=np.exp(z-z.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True)
def grad(x,w,t):
    return x.T@(prob(x,w)-t)/len(x)
def fisher(x,w):
    p=prob(x,w)
    return (x*x).T@(p*(1-p))/len(x)
def scores(a,b,y,w):
    out=[]
    for x in [a,b]:
        l=log_softmax(x@w,axis=1)
        out.extend([-l[np.arange(len(y)),y].mean(),(l.argmax(1)==y).mean()])
    return out
def split(y,s):
    r,t=train_test_split(np.arange(len(y)),test_size=360,stratify=y,random_state=s)
    u,v=train_test_split(r,test_size=360,stratify=y[r],random_state=s+500)
    assert len(set(np.r_[u,v,t]))==len(y)==1797
    return u,v,t
def choose(rows,base):
    return min((r for r in rows if r[-2]<=base[-2]+.03 and r[-1]>=base[-1]-.01),key=lambda r:(r[-4],r[2]))
def run():
    start=time.perf_counter()
    x,y=load_digits(return_X_y=True)
    a=np.c_[x/16,np.ones(len(x))]
    targets=eye[y]
    choices=[]; grid=[]; todo=[]
    reg=[.0001,.0003,.001,.003,.01,.03,.1]
    buf=[.03,.1,.3,.6,1,2,3]
    for s in range(147,157):
        rng=np.random.default_rng(s)
        u,v,t=split(y,s)
        perm=np.r_[rng.permutation(64),64]
        b=a[:,perm].copy()
        w=np.zeros((65,10))
        for i in rng.choice(u,(600,64)):
            w-=.4*grad(a[i],w,targets[i])
        batches=rng.choice(u,(600,64))
        m=rng.choice(u,64,replace=False)
        z=a[m]; soft=prob(z,w); hard=eye[y[m]]
        f=fisher(a[u],w); f/=f.mean()
        def val(model):
            return scores(a[v],b[v],y[v],model)
        def fit(method,k):
            h=w.copy()
            for i in batches:
                g=grad(b[i],h,targets[i])
                if method in ('KL','Replay'):
                    g+=k*grad(z,h,soft if method=='KL' else hard)
                elif k:
                    g+=k*(h-w)*(f if method=='EWC' else 1)
                h-=.4*g
            return h
        free=fit('Tune',0)
        base=val(free)
        keep={'Frozen':w,'Tune':free}
        for method,levels in [('Frozen',[]),('Tune',[]),('L2',reg),('EWC',reg),('KL',buf),('Replay',buf)]:
            models={0:keep.get(method,free)}
            models.update({k:fit(method,k) for k in levels})
            rows=[(s,method,k,*val(h)) for k,h in models.items()]
            grid.extend(rows)
            pick=choose(rows,base) if levels else rows[0]
            choices.append(pick); keep[method]=models[pick[2]]
        todo.append((s,perm,t,keep))
    cols='seed method weight A_ce A_acc B_ce B_acc'.split()
    for name,data in [('validation',grid),('choices',choices)]:
        pd.DataFrame(data,columns=cols).to_csv(name+'.csv',index=False)
    rows=[]
    for s,p,t,models in todo:
        for method,h in models.items():
            rows.append((s,method,*scores(a[t],a[t][:,p],y[t],h)))
    r=pd.DataFrame(rows,columns=cols[:2]+cols[3:])
    r.to_csv('test.csv',index=False)
    info=[{k:v for k,v in i.items() if k!='filepath'} for i in threadpool_info()]
    assert all(i['num_threads']==1 for i in info)
    with open('environment.json','w') as file:
        json.dump(dict(platform=platform.platform(),python=sys.version,threads=info,
            versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,reportlab]},
            elapsed=time.perf_counter()-start,choices_sha256=hashlib.sha256(open('choices.csv','rb').read()).hexdigest()),file,indent=2)
    print(r.groupby('method')[cols[3:]].agg(['mean','std']).to_string())
if __name__=='__main__': run()
