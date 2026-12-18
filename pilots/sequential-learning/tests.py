from pilot import *
x=np.random.default_rng(3).normal(size=(12,5))
w=x[:5,:].copy()
p=prob(x,w)
assert np.allclose(grad(x,w,p),0)
assert np.allclose(prob(x,w+1),p)
d=np.zeros_like(w);d[2,3]=1e-5
assert np.isclose(((grad(x,w+d,p)-grad(x,w-d,p))/2e-5)[2,3],fisher(x,w)[2,3])
assert choose([(1,'m',2,0,1,.14,.99),(1,'m',0,.3,1,.1,.95)],(.3,1,.1,.95))[2]==0
if '--results' in sys.argv:
    v,c,t=[pd.read_csv(k+'.csv',float_precision='round_trip') for k in ('validation','choices','test')]
    assert len(v)==340 and len(c)==len(t)==60
    assert hashlib.sha256(open('choices.csv','rb').read()).hexdigest()==json.load(open('environment.json'))['choices_sha256']
    for s,g in v.groupby('seed'):
        b=g[g.method=='Tune'].values[0]
        for method,h in g.groupby('method'):
            pred=choose(h.values,b) if len(h)>1 else h.values[0]
            assert list(pred)==list(c[(c.seed==s)&(c.method==method)].values[0])
    t=t.set_index('seed')
    assert all(set(h.index)==set(range(147,157)) for _,h in t.groupby('method'))
    delta=t[t.method=='KL'].iloc[:,1:]-t[t.method=='Tune'].iloc[:,1:]
    assert (delta.A_ce<0).all() and np.isclose(delta.A_ce.mean(),-.70056939)
    assert ((delta.B_ce<=.03)&(delta.B_acc>=-.01)).sum()==7
    assert delta.B_ce.mean()<.03 and delta.B_acc.mean()>-.01
print('Passed')
