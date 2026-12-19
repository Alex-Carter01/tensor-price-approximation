import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS']:
    os.environ[k]='1'
import numpy as np
from scipy.special import softmax, log_softmax
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_digits
from threadpoolctl import threadpool_info
import platform,sys,time,csv,json
from importlib.metadata import version

def bias(x):
    return np.column_stack((x,np.ones(len(x))))

def features(x,v):
    return bias(np.tanh(x@v))

def gradients(x,h,w,d):
    return x.T@((d@w[:-1].T)*(1-h[:,:-1]**2)), h.T@d

def compress(state,h,w,r=16):
    a=h.T@h/len(h)
    b=a@w
    if state:
        u,d,c=state
        a+=(u*d)@u.T
        b+=u@c
    d,u=np.linalg.eigh(a)
    u=u[:,-r:].copy()
    return u,d[-r:].copy(),u.T@b

def penalty(state,w):
    u,d,c=state
    return u@(d[:,None]*(u.T@w)-c)

def retain(state,x,z,s,t):
    parts=((x[:,:64]*16).astype('uint8'),z,np.random.default_rng(30000*s+t).random(len(x)))
    if state:
        parts=tuple(np.concatenate(pair) for pair in zip(state,parts))
    i=parts[-1].argsort()[:64]
    return tuple(a[i] for a in parts)

def design(x,s,t):
    return bias(x if t==0 else x[:,np.random.default_rng(10000*s+t).permutation(64)])

def train(x,y,s,m,mobile):
    v=np.random.default_rng(s).normal(0,1/8,(65,64))
    w=np.zeros((65,10))
    state=None
    replay=m in ('Replay','Stop')
    for t in range(10):
        a=design(x,s,t)
        if t and replay:
            old=bias(state[0]/16)
        for i in np.random.default_rng(20000*s+t).integers(0,len(x),size=(600,64)):
            batch=a[i]
            h=features(batch,v)
            d=(softmax(h@w,axis=1)-y[i])/len(i)
            if mobile:
                gv,gw=gradients(batch,h,w,d)
            else:
                gw=h.T@d
            if t and replay:
                f=features(old,v)
                e=.01*(f@w-state[1])/len(old)
                if mobile and m=='Replay':
                    dv,dw=gradients(old,f,w,e)
                    gv+=dv
                    gw+=dw
                else:
                    gw+=f.T@e
            elif t and m=='R16':
                gw+=.01/t*penalty(state,w)
            w-=.1*gw
            if mobile:
                v-=.1*gv
        if replay:
            state=retain(state,a,features(a,v)@w,s,t)
            if t:
                del old,f,e
        elif m=='R16':
            state=compress(state,features(a,v),w)
        size=sum(q.nbytes for q in state or ())
        assert size==(0 if m=='Tune' else 9728)
        del a,batch,h,d
        yield v,w,size

def evaluate(x,y,s,train_idx,test_idx,m,mobile):
    tests=[design(x[test_idx],s,t) for t in range(10)]
    it=train(x[train_idx],np.eye(10)[y[train_idx]],s,m,mobile)
    refs=[]
    new=[]
    elapsed=0
    def score(h):
        p=log_softmax(h@w,axis=1)
        return -p[np.arange(len(p)),y[test_idx]].mean(),(p.argmax(1)==y[test_idx]).mean()
    for t,test in enumerate(tests):
        start=time.process_time()
        v,w,size=next(it)
        elapsed+=time.process_time()-start
        refs.append(features(test,v))
        if t:
            new.append(score(refs[-1]))
    final=[features(z,v) for z in tests[:-1]]
    drift=np.mean([np.linalg.norm((a-b)[:,:-1])/np.linalg.norm(b[:,:-1]) for a,b in zip(final,refs)])
    return [s,'Train' if mobile else 'Fixed',m,*np.mean(list(map(score,final)),0),*np.mean(new,0),drift,size,elapsed]

def run():
    x,y=load_digits(return_X_y=True)
    x=x/16
    packages=['numpy','scipy','scikit-learn','threadpoolctl','reportlab']
    with open('environment.json','w') as f:
        json.dump(dict(python=sys.version,platform=platform.platform(),threads=threadpool_info(),
                       packages={k:version(k) for k in packages}),f,indent=2)
    with open('results.csv','w') as f:
        c=csv.writer(f,lineterminator='\n')
        c.writerow('seed map method old_ce old_acc new_ce new_acc drift bytes cpu_s'.split())
        for s in range(147,157):
            a,b=train_test_split(np.arange(len(y)),test_size=360,stratify=y,random_state=s)
            u,_=train_test_split(a,test_size=360,stratify=y[a],random_state=s+500)
            for mobile in (False,True):
                for m in ['Tune','R16','Replay']+['Stop']*mobile:
                    c.writerow(evaluate(x,y,s,u,b,m,mobile))
            f.flush()
            print(s,flush=True)
if __name__=='__main__':
    run()
