import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np, pandas as pd, scipy, sklearn, sys, platform, json, hashlib, reportlab
from scipy.special import log_softmax
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.extmath import randomized_svd
from threadpoolctl import threadpool_info

methods=['weight','local','separate','joint','cal_ce']
def center(x):
    return x-x.mean(1,keepdims=True)
def sq(x):
    return (x*x).sum()/len(x)
def ce(z,y):
    return -log_softmax(z,axis=1)[np.arange(len(y)),y].mean()
def split(y,s):
    a,t=train_test_split(np.arange(len(y)),test_size=.2,stratify=y,random_state=s)
    u,v=train_test_split(a,test_size=.25,stratify=y[a],random_state=s+500)
    return u,v,t
def truncate(w,r,s):
    if r==32:
        return w
    if s is None:
        u,d,v=np.linalg.svd(w,full_matrices=False)
    else:
        u,d,v=randomized_svd(w,r,n_oversamples=2,n_iter=0,random_state=s)
    return (u[:,:r]*d[:r])@v[:r]
def forward(x,w,b):
    h=np.tanh(x@w[0]+b[0])
    g=np.tanh(h@w[1]+b[1])
    return h,g,center(g@w[2]+b[2])
def evaluate(x,y,w,b,d,test=False):
    h,g,z=forward(x,w,b)
    a,c=x@d[0],h@d[1]
    p=center((((a*(1-h*h))@w[1])*(1-g*g))@w[2])
    q=center((c*(1-g*g))@w[2])
    def logits(t):
        return forward(x,[w[0]+t*d[0],w[1]+t*d[1],w[2]],b)[2]
    full=logits(1)
    if test:
        return dict(dist=sq(full-z),test_ce=ce(full,y),dense=ce(z,y),
                    accuracy=(full.argmax(1)==y).mean(),dense_acc=(z.argmax(1)==y).mean())
    def err(change,linear):
        return np.sqrt(sq(change-linear)/sq(change))
    eps=1e-5
    return dict(weight=sum((v*v).sum() for v in d),local=sq(a)+sq(c),
                separate=sq(p)+sq(q),joint=sq(p+q),cal_ce=ce(full,y),
                fd=err((logits(eps)-logits(-eps))/(2*eps),p+q),
                tenth=err(logits(.1)-z,.1*(p+q)),residual=err(full-z,p+q))
def run():
    X,Y=load_digits(return_X_y=True)
    pending=[]; choices=[]
    for seed in range(147,157):
        train,val,test=split(Y,seed)
        mu=X[train].mean(0)
        net=MLPClassifier((64,64),activation='tanh',solver='lbfgs',random_state=seed,
                          max_iter=500,tol=1e-6).fit((X[train]-mu)/16,Y[train])
        assert net.n_iter_<500
        w,b=net.coefs_,net.intercepts_
        for budget in (40,48):
            rows=[]; deltas=[]
            for r in range(budget-32,33,2):
                for variant in range(5):
                    ranks=(r,budget-r)
                    d=[truncate(w[i],k,None if not variant else seed*10000+100*i+5*k+variant)-w[i]
                       for i,k in enumerate(ranks)]
                    rows.append(dict(seed=seed,budget=budget,r1=r,r2=budget-r,variant=variant,
                                     kind='single' if 32 in ranks else 'both',
                                     **evaluate((X[val]-mu)/16,Y[val],w,b,d)))
                    deltas.append(d)
            df=pd.DataFrame(rows)
            for m in methods:
                choices.append((seed,budget,m,df[m].idxmin()))
            pending.append((df,deltas,w,b,test,mu))
    keys=['seed','budget']
    frozen=pd.DataFrame(choices,columns=keys+['method','candidate'])
    frozen.to_csv('frozen.csv',index=False)
    digest=hashlib.sha256(open('frozen.csv','rb').read()).hexdigest()
    frames=[]
    for df,deltas,w,b,test,mu in pending:
        stats=pd.DataFrame([evaluate((X[test]-mu)/16,Y[test],w,b,d,True) for d in deltas])
        frames.append(pd.concat([df,stats],axis=1).rename_axis('candidate').reset_index())
    cases=pd.concat(frames,ignore_index=True)
    cases.to_csv('cases.csv',index=False)
    summary=[]
    for (s,k),group in cases.groupby(keys):
        for kind,g in [('all',group),*group.groupby('kind')]:
            corr=g[methods+['dist','test_ce']].corr('spearman')
            for m in methods:
                row=g.loc[g[m].idxmin()]
                summary.append(dict(seed=s,budget=k,kind=kind,method=m,rho=corr.loc[m,'dist'],
                                    ce_rho=corr.loc[m,'test_ce'],regret=row.test_ce-g.test_ce.min(),
                                    ce=row.test_ce,accuracy=row.accuracy,candidate=row.candidate))
    out=pd.DataFrame(summary)
    out.to_csv('summary.csv',index=False)
    with open('environment.json','w') as f:
        json.dump(dict(python=sys.version,platform=platform.platform(),threads=[{k:v for k,v in lib.items() if k!='filepath'} for lib in threadpool_info()],
                       versions={m.__name__:m.__version__ for m in [np,pd,scipy,sklearn,reportlab]},
                       frozen_sha256=digest),f,indent=2)
if __name__=='__main__':
    run()
