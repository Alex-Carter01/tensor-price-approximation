from run import *
rng=np.random.default_rng(90)
full=low=buffer=None
hist=[]
for t in range(5):
    x=decode(rng.integers(0,17,(125,64),dtype=np.uint8))
    w=rng.normal(size=(65,10))
    hist.append((x,x@w))
    full=moments(full,x,w,0)
    low=moments(low,x,w,65)
    buffer=retain(buffer,x,w,147,t,'Log64')
    priorities=np.concatenate([np.random.default_rng(30000*147+j).random(len(x)) for j in range(t+1)])
    idx=priorities.argsort()[:64]
    for v,expected in zip((decode(buffer[0]),buffer[1],buffer[2]),(np.vstack([a for a,b in hist]),np.vstack([b for a,b in hist]),priorities)):
        np.testing.assert_array_equal(v,expected[idx])
    probe=rng.normal(size=w.shape)
    explicit=np.mean([a.T@(a@probe-b)/len(a) for a,b in hist],axis=0)
    for state in (full,low):
        np.testing.assert_allclose(derivative(state,probe)/(t+1),explicit,atol=1e-11,rtol=1e-12)
print('Final maximum absolute full-gradient error',abs(derivative(full,probe)/5-explicit).max())
ctl=pd.read_csv('controls.csv')
assert len(ctl)==1100
allruns=pd.read_csv('others.csv')
assert len(allruns)==6600 and np.isfinite(allruns.ce).all()
assert len(pd.read_csv('cost.csv'))==140
print('Checks passed')
