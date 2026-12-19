from run import *
from numpy.testing import assert_allclose

rng=np.random.default_rng(326)
rand=rng.standard_normal
v,w=rand((4,5)),rand((6,3))
x=rand((30,4))
z=rand((30,3))
def loss(a,b):
    return np.sum((features(x,a)@b-z)**2)/60
h=features(x,v)
dv,dw=gradients(x,h,w,(h@w-z)/30)
for param,grad in [(v,dv),(w,dw)]:
    direction=rand(param.shape)
    base=param.copy()
    param[:]=base+1e-6*direction
    hi=loss(v,w)
    param[:]=base-1e-6*direction
    lo=loss(v,w)
    param[:]=base
    assert_allclose((hi-lo)/2e-6,(direction*grad).sum(),atol=1e-7)
state=None
direct=0
for _ in range(3):
    a=features(rand(x.shape),v)
    teacher=rand(w.shape)
    state=compress(state,a,teacher,6)
    direct+=a.T@(a@w-a@teacher)/len(a)
    assert_allclose(penalty(state,w),direct,atol=1e-11)
u,d,c=compress(None,h,w,2)
assert_allclose(u.T@u,np.eye(2),atol=1e-12)
assert_allclose(d,np.linalg.eigvalsh(h.T@h/len(h))[-2:])
assert_allclose(penalty((u,d,c),w),0,atol=1e-12)
pixels=bias(rng.integers(0,17,(200,64))/16)
logits=rand((200,10))
state=None
for t,j in enumerate([slice(100),slice(100,200)]):
    state=retain(state,pixels[j],logits[j],147,t)
idx=np.concatenate([np.random.default_rng(30000*147+t).random(100) for t in range(2)]).argsort()[:64]
assert_allclose(state[0]/16,pixels[idx,:64])
assert_allclose(state[1],logits[idx])
assert sum(a.nbytes for a in state)==9728
if '--results' in sys.argv:
    with open('results.csv') as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==70
    assert {(int(q['seed']),q['map'],q['method']) for q in rows}=={
        (s,k,m) for s in range(147,157) for k in ('Fixed','Train')
        for m in ('Tune','Replay','Stop','R16') if k=='Train' or m!='Stop'}
    for q in rows:
        assert (float(q['drift'])==0)==(q['map']=='Fixed')
        assert int(q['bytes'])==(0 if q['method']=='Tune' else 9728)
        for k in ('old','new'):
            assert 0<=float(q[k+'_acc'])<=1 and 0<float(q[k+'_ce'])<np.inf
        assert float(q['cpu_s'])>0
print('Checks passed')
