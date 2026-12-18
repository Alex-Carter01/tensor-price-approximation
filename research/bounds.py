from experiment import *
a=pd.read_csv('cases.csv')
out=[]
for tree in [0,1]:
    for name,X in coords.items():
        ratios=[]
        for n in [2,3]:
            for e in it.combinations(range(8),n):
                v=sum(bool(c.intersection(e) and set(e)-c) for c in cuts(tree))
                w=sum(np.linalg.norm(X[i]-X[j]) for i,j in it.combinations(e,2))/(n-1)
                ratios.append(v/w)
        g=a[(a.tree==tree)&(a.cond=='equal')].copy()
        P=g[name].values
        low=np.ceil(min(ratios)*P/len(cuts(tree))-1e-10).astype(int)
        high=np.floor(max(ratios)*P+1e-10).astype(int)
        if not tree:high=np.floor(np.sqrt(high)).astype(int)
        assert ((low<=g.peak)&(high>=g.peak)).all()
        lb=np.maximum(0,1-g.r/2.**low)
        assert (lb<=g.lower+1e-10).all()
        out.append([tree,name,min(ratios),max(ratios),len(g),sum(lb>0),sum(g.lower>0),sum(2**high<=g.r),sum(g.lower==0)])
print(pd.DataFrame(out,columns='tree name alpha beta n positive possible zero feasible'.split()).to_string(index=False))
g=a.pivot(index=['group','id','r'],columns='tree',values=['lower','drop'])
print('chain strictly better',sum(g['drop'][0]+1e-10<g['lower'][1]),'tree strictly better',sum(g['drop'][1]+1e-10<g['lower'][0]))
print('maximum drop advantage lost', (a['drop']-a.best).max())
