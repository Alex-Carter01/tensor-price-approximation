"""Exploratory precision check. Run next to the matched study's run.py."""
import run as r
from run import np,pd
tri=np.triu_indices(65)
def unpack(p):
    u=p.astype(np.uint32)@np.array([1,256,65536],dtype=np.uint32)
    g=np.empty((65,65),dtype=np.int64)
    g[tri]=u
    g[(tri[1],tri[0])]=u
    return g

def update(state,x,w,m):
    if m=='R32f':
        new=r.moments(tuple(a.astype(float) for a in state) if state else None,x,w,32)
        return tuple(a.astype(np.float32) for a in new)
    q=(x*16).astype(np.int64)
    assert np.array_equal(q/16,x)
    g=q.T@q
    b=g.astype(float)@w/(256*len(x))
    if state:
        g+=unpack(state[0])
        b+=state[1]
    assert g.min()>=0 and g.max()<2**24
    p=(g[tri][:,None]>>np.array([0,8,16])).astype(np.uint8)
    assert np.array_equal(unpack(p),g)
    return p,b.astype(np.float32)

def simulate():
    x,y=r.load_digits(return_X_y=True)
    rows=[]
    for s in range(147,157):
        rest,test=r.train_test_split(np.arange(len(x)),stratify=y,test_size=360,random_state=s)
        train,_=r.train_test_split(rest,stratify=y[rest],test_size=360,random_state=s+500)
        labs=np.eye(10)[y[train]]
        for m in ('Packed','R32f'):
            state=None
            w=np.zeros((65,10))
            for t in range(10):
                a=r.design(x[train]/16,s,t)
                if state:
                    decoded=(unpack(state[0])/(256*len(a)),state[1].astype(float)) if m=='Packed' else tuple(v.astype(float) for v in state)
                for i in np.random.default_rng(20000*s+t).integers(0,len(a),(600,64)):
                    g=a[i].T@(r.soft(a[i]@w)-labs[i])/64
                    if t:g+=.01/t*r.derivative(decoded,w)
                    w-=.4*g
                if t:del decoded
                state=update(state,a,w,m)
                size=sum(v.nbytes for v in state)
                assert size==dict(Packed=9035,R32f=9728)[m]
                for j in range(t+1) if t==9 else [t]:
                    z=r.log_softmax(r.design(x[test]/16,s,j)@w,axis=1)
                    rows.append([s,m,size,t+1,j+1,-z[np.arange(len(test)),y[test]].mean(),(z.argmax(1)==y[test]).mean()])
    d=pd.DataFrame(rows,columns='seed method bytes step task ce acc'.split())
    d.to_csv('precision.csv',index=False)
    for sub in [d.query('step==10 and task<10'),d.query('step==task and task>1')]:
        print(sub.groupby('method')[['ce','acc']].mean())
if __name__=='__main__':simulate()
