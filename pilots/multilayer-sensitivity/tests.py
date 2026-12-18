import pilot as p
from pilot import np, pd
import json, hashlib
x,y=p.load_digits(return_X_y=True)
for s in range(147,157):
    parts=p.split(y,s)
    assert [len(a) for a in parts]==[1077,360,360]
    assert np.array_equal(np.sort(np.concatenate(parts)),np.arange(len(y)))
env=json.load(open('environment.json'))
assert all(t['num_threads']==1 for t in env['threads'])
assert hashlib.sha256(open('frozen.csv','rb').read()).hexdigest()==env['frozen_sha256']
c=pd.read_csv('cases.csv')
f=pd.read_csv('frozen.csv')
r=pd.read_csv('summary.csv')
assert (len(c),len(f),len(r))==(1100,100,300)
assert c.fd.max()<1e-7
assert (c.r1+c.r2==c.budget).all()
assert (c.r1<=32).all() and (c.r2<=32).all()
one=c.query("kind=='single'")
assert np.allclose(one.joint,one.separate)
for (seed,budget),g in c.groupby(['seed','budget']):
    assert len(g)==(65 if budget==40 else 45)
    for m in p.methods:
        row=g.loc[g[m].idxmin()]
        assert f.query('seed==@seed and budget==@budget and method==@m').candidate.item()==row.candidate
        a=r.query("seed==@seed and budget==@budget and method==@m and kind=='all'").iloc[0]
        assert np.isclose(a.regret,row.test_ce-g.test_ce.min())
        assert np.isclose(p.scipy.stats.spearmanr(g[m],g.dist).statistic,a.rho)
print('Checks passed')
