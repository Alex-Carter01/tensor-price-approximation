from study import *
from scipy.special import logsumexp

def read(path):
    return pd.read_csv(path,dtype={'order':str})
c=read('cases.csv')
s=read('selected.csv')
assert len(c)==21600 and len(s)==210
assert np.isfinite(log_softmax([1e4,-1e4])).all()
x,y=load_digits(return_X_y=True)
rows=[]
for (seed,cap),a in c.groupby(['seed','cap']):
    assert a.order.tolist()==names
    u,v,t=split(y,seed)
    tr=(x[u]-x[u].mean(0))/16
    model=LogisticRegression(max_iter=2000,tol=1e-8).fit(tr,y[u])
    z=model.decision_function(tr)
    p=np.exp(log_softmax(z,axis=-1))
    w=center(model.coef_.T)
    def winner(k):
        cutoff=min(a[k])+1e-10
        return min(i for i,h in enumerate(a[k]) if h<=cutoff)
    sel=s.query('seed==@seed and cap==@cap').set_index('method')
    for k in scores:
        assert sel.loc[k,'order']==names[winner(k)]
    for j in {winner('kl_full'),winner('fisher'),seed}:
        d=tr@(tt(w,indices[j],cap)[0]-w)
        h=d-(d*p).sum(1,keepdims=True)
        for scale,key in [(1.,'kl_full'),(.001,'kl_small')]:
            exact=logsumexp(scale*h,b=p,axis=1).mean()
            assert abs(exact-a.iloc[j][key])<1e-12
    err=abs(a.fisher/a.kl_full-1)
    tiny=abs(a.fisher*1e-6/a.kl_small-1)
    assert tiny.max()<.003
    r=sel.loc['kl_full']
    rows.append([seed,cap,*[r.delta-sel.loc[k].delta for k in ['fisher','activation','validation','entropy']],r.order!=sel.loc['fisher','order'],err.median(),tiny.max(),spearmanr(a.fisher.round(10),a.kl_full.round(10)).statistic])
q=pd.DataFrame(rows,columns='seed cap vs_fisher vs_activation vs_validation vs_entropy different median_error max_small_error rho_fk'.split())
q.to_csv('pairs.csv',index=False)
print(q.groupby('cap').mean().to_string(),q.groupby('cap').vs_fisher.describe(),q.max_small_error.max())
print(q.pivot(index='seed',columns='cap',values='vs_fisher'))
if len(sys.argv)>1:
    for file,keys in [('cases',['seed','cap','order']),('selected',['seed','cap','method'])]:
        old=read(os.path.join(sys.argv[1],file+'.csv')).set_index(keys).sort_index()
        new=read(file+'.csv').set_index(keys).loc[old.index,old.columns]
        pd.testing.assert_frame_equal(old,new,atol=1e-10,rtol=0)
    print('Archive matches')
