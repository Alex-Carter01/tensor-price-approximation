import os
for name in ('OPENBLAS','MKL','OMP','BLIS'):
    os.environ[name+'_NUM_THREADS']='1'
import numpy as np
import pandas as pd
import json, time, platform, sys, sklearn, scipy, reportlab, threadpoolctl
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import log_softmax

sizes={'Tune':0,'KL64':38400,'R16':9728,'Full':39000,'Log64':9728,'Log86':9632}
methods=[('Tune',0),('KL64',.3)]+[(m,l) for l in (.01,.005,.02) for m in list(sizes)[2:]]

def soft(z):
    p=np.exp(z-z.max(axis=1,keepdims=True))
    return p/p.sum(axis=1,keepdims=True)

def moments(state,x,w,rank):
    a=x.T@x/len(x)
    b=a@w
    if state:
        if rank:
            u,v,h=state
            a+=(u*v)@u.T
            b+=u@h
        else:
            a+=state[0]
            b+=state[1]
    if not rank:
        return a,b
    d,u=np.linalg.eigh(a)
    u=u[:,-rank:].copy()
    return u,d[-rank:].copy(),u.T@b

def derivative(state,w):
    if len(state)==2:
        return state[0]@w-state[1]
    u,v,h=state
    return u@(v[:,None]*(u.T@w)-h)

def retain(state,x,w,seed,t,m):
    z=x@w
    pixels=x[:,:64].copy()
    if m=='KL64':
        z=soft(z)
    else:
        pixels=(pixels*16).astype('uint8')
        if m=='Log86':
            z=z.astype('float32')
    new=(pixels,z,np.random.default_rng(30000*seed+t).random(len(x)))
    if state:
        new=tuple(np.concatenate(pair) for pair in zip(state,new))
    selected=np.argsort(new[-1])[:int(m[-2:])]
    return tuple(arr[selected] for arr in new)

def decode(p):
    return np.column_stack((p/16 if p.dtype==np.uint8 else p,np.ones(len(p))))

def design(x,s,t):
    perm=np.random.default_rng(10000*s+t).permutation(64) if t else np.arange(64)
    return np.column_stack((x[:,perm],np.ones(len(x))))

def task(state,x,y,w,s,t,m,l):
    replay=m.startswith(('Log','KL'))
    if replay and state:
        old=decode(state[0])
        target=state[1]
    for i in np.random.default_rng(20000*s+t).integers(0,len(x),(600,64)):
        a=x[i]
        g=a.T@(soft(a@w)-y[i])/64
        if state:
            if replay:
                z=old@w
                if m=='KL64':
                    z=soft(z)
                g+=l*(old.T@(z-target)/len(old))
            else:
                g+=l/t*derivative(state,w)
        w-=.4*g
    if m=='Tune':
        return None
    if replay:
        return retain(state,x,w,s,t,m)
    return moments(state,x,w,16 if m=='R16' else 0)

def run():
    x,y=load_digits(return_X_y=True)
    x=x/16
    records=[]
    costs=[]
    for s in range(147,157):
        rest,test=train_test_split(np.arange(len(x)),stratify=y,test_size=360,random_state=s)
        train,_=train_test_split(rest,stratify=y[rest],test_size=360,random_state=s+500)
        inputs,labels=x[train],np.eye(10)[y[train]]
        tests=[design(x[test],s,j) for j in range(10)]
        for m,l in methods:
            w=np.zeros((65,10))
            state=None
            elapsed=0
            for t in range(10):
                start=time.process_time()
                state=task(state,design(inputs,s,t),labels,w,s,t,m,l)
                elapsed+=time.process_time()-start
                size=sum(a.nbytes for a in state or ())
                assert size==sizes[m]
                for j,a in enumerate(tests[:t+1]):
                    z=log_softmax(a@w,axis=1)
                    records.append([s,m,l,t+1,j+1,-z[np.arange(len(test)),y[test]].mean(),(z.argmax(1)==y[test]).mean()])
            costs.append([s,m,l,size,elapsed])
        print(s,flush=True)
    data=pd.DataFrame(records,columns='seed method strength step task ce acc'.split())
    ctl=data.method.isin(['Tune','KL64'])
    data[ctl].drop(columns='strength').to_csv('controls.csv',index=False)
    data[~ctl].to_csv('others.csv',index=False,float_format='%.12g')
    pd.DataFrame(costs,columns='seed method strength bytes cpu_s'.split()).to_csv('cost.csv',index=False)
    meta=dict(python=sys.version,platform=platform.platform(),threads=threadpoolctl.threadpool_info())
    with open('environment.json','w') as f:
        json.dump(meta,f,indent=2)
    with open('requirements.txt','w') as f:
        for p in (np,pd,sklearn,scipy,reportlab,threadpoolctl):
            print(('scikit-learn' if p==sklearn else p.__name__)+'=='+p.__version__,file=f)
if __name__=='__main__':
    run()
