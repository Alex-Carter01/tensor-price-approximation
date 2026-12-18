from pilot import *
assert choose(np.array([1e-11,0.]))==0
for f,k,prices in [(16,3,[14,24]),(32,1,[12,22]),(64,10,[198,354])]:
    m=f.bit_length()-1
    a=np.random.default_rng(4).normal(size=(f,k))
    i=np.arange(f).reshape([2]*m).T.ravel()
    assert np.allclose(tt(a,i,[100]*m)[0],a)
    for c,price in zip(([4,6] if f==64 else [1,2]),prices):
        caps=[c]*m if f==64 else [c]*2+[1]*(m-2)
        assert tt(a,i,caps)[1]+k==price
assert np.allclose(logits(np.array([[2.]])),[[-1.,1.]])
s=pd.read_csv('selected.csv')
r=pd.read_csv('cases.csv')
z=pd.read_csv('frozen.csv')
assert len(s)==1260 and len(r)==25920 and len(z)==1080
assert r.kl.min()>-1e-10
for group,data in r.groupby(keys):
    mask=lambda df: (df[keys]==list(group)).all(axis=1)
    selected=s[mask(s)].set_index('method')
    frozen=z[mask(z)].set_index('method')
    for method in methods+['uniform']:
        if method=='uniform':
            vals=data[['ce','accuracy']].mean()
        else:
            vals=data.iloc[choose(data[method].values)]
            assert selected.order[method]==vals.order==frozen.order[method]
        assert np.allclose([vals.ce,vals.accuracy],[selected.ce[method],selected.accuracy[method]])
    assert np.allclose(selected.gap,selected.ce-selected.ce.entropy)
print('Checks passed')
