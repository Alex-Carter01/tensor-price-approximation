from experiment import *
rng=np.random.default_rng(491)
orders=np.stack([rng.permutation(8) for _ in range(24)])
np.savetxt('orders.txt',orders,fmt='%i')
def evaluate_orders(m,p,y,tree):
    inv=np.argsort(orders)
    h=-p*np.log2(p)-(1-p)*np.log2(1-p)
    d={}
    for name,X in coords.items():
        lengths=np.stack([sum(np.linalg.norm(X[inv[:,i]]-X[inv[:,j]],axis=1) for i,j in it.combinations(e,2))/(len(e)-1) for e in m],axis=1)
        d[name]=lengths.sum(1); d['w'+name]=lengths@h
    B=np.stack([np.stack([(np.isin(inv[:,e],list(c)).sum(1)%len(e))>0 for e in m],axis=1) for c in cuts(tree)],axis=1)
    d['entropy']=(B@h).sum(1)
    vals=[]
    for mask in it.product([0,1],repeat=len(m)):
        s=np.ones(1)
        for q in p[np.array(mask,bool)]:s=np.kron(s,[1-q,q])
        vals.append(sum(sorted(s,reverse=True)[2:]))
    tails=np.array(vals)[B@(2**np.arange(len(m))[::-1])]
    d['lower']=tails.max(1);d['tail_sum']=tails.sum(1)
    Y=np.stack([y.reshape([2]*8).transpose(o).ravel() for o in orders])
    d['svd']=np.sum((svdfit(Y,2,tree)-Y)**2,axis=1)
    assert (d['lower']<=d['svd']+1e-9).all() and (d['svd']<=d['tail_sum']+1e-9).all()
    return pd.DataFrame(d)
out=[]
for group in ['pair','triple']:
    for i,(cond,m,p) in enumerate(targets(group)):
        if cond!='mixed':continue
        for tree in [0,1]:
            out.append(evaluate_orders(m,np.array(p),tensor(m,p),tree).assign(group=group,id=i,tree=tree,order=range(24)))
df=pd.concat(out,ignore_index=True)
df.to_csv('placement.csv',index=False)
results=[]
for key,g in df.groupby(['group','tree','id']):
    for col in ['random','line','grid','cube','wline','wgrid','wcube','entropy','lower','tail_sum','svd']:
        keep=g if col=='random' else g[g[col]<=g[col].min()+1e-10]
        results.append([*key,col,len(keep),keep.svd.mean(),keep.lower.mean()])
a=pd.DataFrame(results,columns=['group','tree','id','policy','ties','error','lb'])
a.to_csv('selection.csv',index=False)
print(a.groupby(['group','tree','policy']).error.mean().unstack().T)
