import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, pandas as pd
from scipy.stats import spearmanr
def match(a):
    if not a:
        yield []
    for j in range(1,len(a)):
        for tail in match(a[1:j]+a[j+1:]):
            yield [(a[0],a[j])]+tail
def rot(a):
    return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
rng=np.random.default_rng(147)
bits=np.indices([2]*8).reshape(8,-1)
orders=[np.array(m)[rng.permutation(4)] for m in match(list(range(8)))]
angles=rng.uniform(0,6.28,(4,2))
def data(p,r):
    rows=[]
    for i,m in enumerate(orders):
        y=np.ones(256)
        d=m[:,1]-m[:,0]
        for (a,b),q,(u,v) in zip(m,p,angles):
            mat=rot(u)@np.diag(np.sqrt([1-q,q]))@rot(v).T
            y*=mat[bits[a],bits[b]]
        h=-p*np.log2(p)-(1-p)*np.log2(1-p)
        cuts=[]; tails=[]
        for k in range(1,8):
            mask=(m[:,0]<k)&(m[:,1]>=k)
            cuts.append(mask.sum())
            spec=np.array([1.])
            for q in p[mask]: spec=np.kron(spec,[1-q,q])
            tails.append(sum(sorted(spec,reverse=True)[r:]))
            s=np.linalg.svd(y.reshape(2**k,-1),compute_uv=False)
            assert np.isclose(sum(s[r:]**2),tails[-1])
        assert sum(cuts)==sum(d) and np.isclose(y@y,1)
        rows.append(dict(layout=i,edges=' '.join(str(a)+str(b) for a,b in m),price=sum(d),
            chord=sum(np.sin(d*np.pi/8)/np.sin(np.pi/8)),peak=max(cuts),weighted=d@h,
            bound=max(tails),sum_tail=sum(tails),target=y))
    return pd.DataFrame(rows)
def forward(w):
    z=[np.ones((len(w[0]),1,1))]
    for a in w:
        z.append((z[-1]@a).reshape(len(a),-1,a.shape[2]//2))
    return z
def backward(w,z,y):
    g=(z[-1][:,:,0]-y)[:,:,None]
    grad=[]
    for a,b in zip(w[::-1],z[-2::-1]):
        g=g.reshape(b.shape[0],b.shape[1],-1)
        grad.append(b.transpose(0,2,1)@g)
        g=g@a.transpose(0,2,1)
    return grad[::-1]
def train(y,r,seed):
    gen=np.random.default_rng(seed)
    ranks=[1]+[r]*7+[1]
    w=[np.tile(gen.normal(size=(a,2*b))/(2*b)**.5,(len(y),1,1)) for a,b in zip(ranks,ranks[1:])]
    m=[0]*8; v=[0]*8
    out={}
    for t in range(401):
        z=forward(w)
        if t in [0,50,200,400]:
            out['loss'+str(t)]=np.sum((z[-1][:,:,0]-y)**2,axis=1)
        if t==400: break
        grad=backward(w,z,y)
        if t==0:
            for j in range(8):
                def f(): return .5*np.sum((forward(w)[-1][0,:,0]-y[0])**2)
                w[j][0,0,0]+=1e-6
                hi=f()
                w[j][0,0,0]-=2e-6
                lo=f()
                w[j][0,0,0]+=1e-6
                assert abs((hi-lo)/2e-6-grad[j][0,0,0])<1e-7
        for j,g in enumerate(grad):
            m[j]=.9*m[j]+.1*g
            v[j]=.999*v[j]+.001*g*g
            w[j]-=.03*(m[j]/(1-.9**(t+1)))/(np.sqrt(v[j]/(1-.999**(t+1)))+1e-8)
    return out
if __name__=='__main__':
    all_runs=[]
    for r in [4,2]:
        for name,p in [('equal',[.5]*4),('mixed',[.5,.3,.05,.005]),('reverse',[.005,.05,.3,.5])]:
            df=data(np.array(p),r)
            y=np.stack(df.pop('target'))
            for seed in range(5):
                run=df.assign(rank=r,condition=name,seed=seed,**train(y,r,seed))
                assert (run.loss400+1e-9>=run.bound).all()
                all_runs.append(run)
            print(r,name,flush=True)
    pd.concat(all_runs).to_csv('runs.csv',index=False)
