from experiment import *
from fractions import Fraction as F
from math import prod
import glob
def certify(m,p,tree,r):
    masks=[[i for i,e in enumerate(m) if c.intersection(e) and set(e)-c] for c in cuts(tree)]
    def tail(ids):
        s=[F(1)]
        for i in ids:s=[v*t for v in s for t in (1-p[i],p[i])]
        return sum(sorted(s,reverse=True)[r:],F(0))
    lo=max(map(tail,masks))
    hi=min(1-prod(1-p[i] for i in range(len(p)) if i not in keep) for n in range(len(p)+1) for keep in it.combinations(range(len(p)),n) if all(2**len(set(keep)&set(mask))<=r for mask in masks))
    assert lo<=hi
    return lo,hi
def examples():
    data=[]
    for m,r in [([(0,7),(1,4),(2,3),(5,6)],4), ([(0,1,2),(4,5,6),(3,7)],2)]:
        for k in [3,5,7,9]:
            a,b=F(1,20),F(5,10**k)
            for i,(s,t) in enumerate([(a,b),(b,a)]):
                p=[F(1,2),F(3,10),s,t] if r==4 else [t,s,F(1,2)]
                lo,hi=certify(m,p,0,r)
                assert lo==hi==s
                f=list(map(float,p));y=tensor(m,f)
                d=features(m,f,y,r,0)
                assert abs(d['lower']-float(s))<1e-12
                if r==2:
                    X=np.array(list(it.product(range(4),range(2))))
                    lengths=np.array([sum(np.linalg.norm(X[u]-X[v]) for u,v in it.combinations(e,2))/(len(e)-1) for e in m])
                    fp=np.array(f)
                    d['tall']=sum(lengths);d['wtall']=lengths@(-fp*np.log2(fp)-(1-fp)*np.log2(1-fp))
                if i:
                    for name in ['line','grid','cube','wline','wgrid','wcube','tall','wtall'] if r==2 else ['line','wline']:
                        assert abs(d[name]-prev[name])<1e-12
                prev=d
                data.append(dict(r=r,k=k,swap=i,exact=str(s),**d))
    for tree in (0,1):
        m=[(0,1,2),(3,4,5),(6,7)]
        lo,hi=certify(m,[F(1,2)]*3,tree,2)
        assert lo==hi==F(tree,2)
    pd.DataFrame(data).to_csv('examples.csv',index=False)
def collect():
    df=pd.concat([pd.read_csv(f) for f in sorted(glob.glob('*_?_?.csv'))],ignore_index=True)
    keys=['group','tree','r','id']
    assert len(df)==17500 and not df.duplicated(keys+['seed']).any()
    assert df.groupby(keys).size().eq(5).all()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    q=df.query("tree==0 and group=='pair'").copy()
    q['layout']=q.id%105
    ref=pd.read_csv('v1/runs.csv')
    j=q.merge(ref,left_on=['layout','cond','r','seed'],right_on=['layout','condition','rank','seed'])
    print('Adam differences',len(j),abs(j.loss400_x-j.loss400_y).describe(),(abs(j.loss400_x-j.loss400_y)>1e-7).sum());assert len(j)==3150 and np.allclose(j.loss0_x,j.loss0_y) and abs(j.loss400_x-j.loss400_y).max()<1e-8
    for file in ['digits.csv','runs.csv']:assert open('v1/'+file,'rb').read()==open('repro/'+file,'rb').read()
    rows=[]
    for k,g in df.groupby(keys):
        a=g.iloc[0]
        m=[tuple(map(int,e)) for e in a.edges.split()]
        p=[F(v) for v in a.p.split()]
        lo,hi=certify(m,p,a.tree,a.r)
        assert abs(float(lo)-a.lower)<1e-12 and abs(float(hi)-a['drop'])<1e-12
        if not a.tree:assert a.peak**2<=a.line+1e-10
        rows.append(dict(**dict(zip(keys,k)),exact=int(lo==hi),lo=str(lo),hi=str(hi),best=min(g.als10.min(),g.loss400.min(),a.svd,float(hi))))
    b=df.groupby(keys+['cond']).mean(numeric_only=True).reset_index().merge(pd.DataFrame(rows),on=keys)
    b.to_csv('cases.csv',index=False)
    cols=['lower','drop','svd','als1','als5','als10','loss50','loss200','loss400','best']
    print(b.groupby(keys[:3])[cols].mean().round(5).to_string())
    print(b.groupby(keys[:3]).exact.sum())
    print('exact count',b.exact.sum(),'width',max(b['drop']-b.lower))
    for name,d in [('all',b),('exact',b[b.exact==1]),('zero',b[b['drop']==0])]:
        print(name,len(d),d[cols].mean().round(6).to_dict())
        for metric in ['svd','als10','loss400']:
            print(metric,((d[metric]-d.lower)<1e-6).sum(),(d[metric]-d.best).mean())
    for key,g in b.query("cond=='mixed' and r==2").groupby(['group','tree']):
        print(key,g[['line','grid','cube','wline','wgrid','wcube','entropy','lower','tail_sum','svd','als10','loss400']].round(10).corr('spearman').svd.round(4).values)
    print(b.groupby(['tree','r'])[cols].mean().round(5).to_string())
    print(b.groupby(['tree','r']).exact.sum())
if __name__=='__main__':
    examples()
    collect()
