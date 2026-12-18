from train import *
from itertools import permutations
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from scipy.special import softmax,log_softmax
X,Y=load_digits(return_X_y=True)
x,xt,y,yt=train_test_split(X/16,Y,test_size=.25,stratify=Y,random_state=147)
mu=x.mean(0)
x=x-mu;xt=xt-mu
proto=np.stack([x[y==k].mean(0) for k in range(10)],axis=1)
orders=np.random.default_rng(147).choice(list(permutations(range(6))),60,replace=False,axis=0)
idx=np.stack([np.arange(64).reshape([2]*6).transpose(o).flatten() for o in orders])
undo=np.argsort(idx,axis=1)
rows=[]
r=4
for o,ix in zip(orders,idx):
    ranks=[];ent=[];tails=[]
    for k in range(1,7):
        s=np.linalg.svd(proto[ix].reshape(2**k,-1),compute_uv=False)
        p=s**2/s.dot(s)
        ranks.append(sum(s>1e-10))
        ent.append(-p@np.log2(p+1e-100))
        tails.append(sum(p[r:]))
    rows.append(dict(order=''.join(map(str,o)),logrank=sum(np.log2(ranks)),entropy=sum(ent),tail=sum(tails),max_tail=max(tails)))
results=[]
for seed in range(5):
    gen=np.random.default_rng(seed)
    ranks=[1]+[r]*6
    w=[np.tile(gen.normal(size=(a,2*b))/(2*b)**.5,(len(idx),1,1)) for a,b in zip(ranks,ranks[1:])]
    head=np.tile(gen.normal(size=(r,10))*.3,(len(idx),1,1))
    m=[0]*7;v=[0]*7
    for t in range(151):
        z=forward(w)
        weights=(z[-1]@head)[np.arange(len(idx))[:,None],undo]
        logits=x@weights
        if t==150:
            test=xt@weights
            results.append(pd.DataFrame(rows).assign(seed=seed,
                train=-log_softmax(logits,axis=2)[:,np.arange(len(y)),y].mean(1),
                test=-log_softmax(test,axis=2)[:,np.arange(len(yt)),yt].mean(1),
                accuracy=(test.argmax(2)==yt).mean(1)))
            break
        g=softmax(logits,axis=2)
        g[:,np.arange(len(y)),y]-=1
        dw=(x.T@g/len(y))[np.arange(len(idx))[:,None],idx]
        grad=[z[-1].transpose(0,2,1)@dw]
        g=dw@head.transpose(0,2,1)
        for a,b in zip(w[::-1],z[-2::-1]):
            g=g.reshape(b.shape[0],b.shape[1],-1)
            grad.append(b.transpose(0,2,1)@g)
            g=g@a.transpose(0,2,1)
        for j,(a,d) in enumerate(zip(w+[head],grad[::-1])):
            m[j]=.9*m[j]+.1*d
            v[j]=.999*v[j]+.001*d*d
            a-=.03*(m[j]/(1-.9**(t+1)))/(np.sqrt(v[j]/(1-.999**(t+1)))+1e-8)
    print(seed,flush=True)
a=pd.concat(results)
a.to_csv('digits.csv',index=False)
b=a.groupby('order').mean()
print(b.describe().T,b.corr('spearman').test)
