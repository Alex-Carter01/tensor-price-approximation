import os
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
import itertools, time, sys, json, platform
import numpy as np
import sklearn, scipy, pandas as pd, reportlab, threadpoolctl
from sklearn.datasets import load_digits, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.special import expit

sizes={'Tune':0,'Rank7':896,'Full':1680,'Replay':896}

def prepare(x,train,test):
    a=StandardScaler().fit(x[train])
    p=PCA(13,svd_solver='full').fit(a.transform(x[train]))
    b=StandardScaler().fit(p.transform(a.transform(x[train])))
    def transform(i):
        z=b.transform(p.transform(a.transform(x[i])))
        return np.c_[np.tanh(z),np.ones(len(i))]
    # Minimal adapter payload: two scaler pairs, PCA center and axes.
    return transform(train), transform(test), 8*(16*x.shape[1]+26)

def data(seed):
    for j,(name,loader) in enumerate(zip('WCD',[load_wine,load_breast_cancer,load_digits])):
        x,y=loader(return_X_y=True)
        y=((y==0) if j==0 else y%2).astype(float)
        i,h=train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
        a,b,cost=prepare(x,i,h)
        rng=np.random.default_rng([seed,j])
        yield name,(a,y[i],rng.integers(len(i),size=(600,64)),rng.permutation(len(i))[:8]),(b,y[h]),cost

def merge(state,x,w,rank):
    A=x.T@x/len(x)
    b=A@w
    if state:
        if rank:
            U,d,h=state
            A+=(U*d)@U.T
            b+=U@h
        else:
            A+=state[0]
            b+=state[1]
    if not rank:
        return A,b
    d,U=np.linalg.eigh(A)
    U=U[:,-rank:].copy()
    return U,d[-rank:].copy(),U.T@b

def replay(state,x,w,idx):
    rows=x[idx[:4 if state else 8]]
    z=rows@w
    if state:
        return np.vstack([state[0][:4],rows[:,:-1]]),np.r_[state[1][:4],z]
    return rows[:,:-1].copy(),z

def penalty(m,state,w,t):
    if m=='Replay':
        x,z=state
        e=x@w[:-1]+w[-1]-z
        return np.r_[x.T@e,e.sum()]/len(z)
    if m=='Full':
        A,b=state
        return (A@w-b)/t
    U,d,h=state
    return U@(d*(U.T@w)-h)/t

def fit(m,state,w,t,x,y,batches,idx):
    for i in batches:
        a=x[i]
        g=a.T@(expit(a@w)-y[i])/len(i)
        if state:
            g+=.01*penalty(m,state,w,t)
        w-=.4*g
    if t<2 and m!='Tune':
        state=replay(state,x,w,idx) if m=='Replay' else merge(state,x,w,7 if m=='Rank7' else 0)
    assert sum(z.nbytes for z in state)==sizes[m]
    return state

def run():
    rows=[]
    for s in range(147,159):
        train,test,cost={},{},{}
        for k,a,b,c in data(s):
            train[k],test[k],cost[k]=a,b,c
        for order in map(''.join,itertools.permutations('WCD')):
            for m in sizes:
                w=np.zeros(14)
                state=()
                for t,k in enumerate(order):
                    start=time.process_time()
                    state=fit(m,state,w,t,*train[k])
                    dt=time.process_time()-start
                    for j in order[:t+1]:
                        x,y=test[j]
                        z=x@w
                        rows.append([s,order,m,t+1,j,np.mean((z>=0)==y),np.mean(np.logaddexp(0,z)-y*z),sizes[m],dt if j==k else None])
    pd.DataFrame(rows,columns='seed order method step task acc ce bytes cpu_s'.split()).to_csv('results.csv',index=False,float_format='%.10g')
    json.dump(dict(python=sys.version,platform=platform.platform(),adapter_bytes=cost,packages={m.__name__:m.__version__ for m in (np,pd,sklearn,scipy,reportlab,threadpoolctl)},threads=threadpoolctl.threadpool_info()),open('environment.json','w'),indent=2)

if __name__=='__main__':
    run()
