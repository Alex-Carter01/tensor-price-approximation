import unittest
import run as r
import analysis as a
import numpy as np

class Checks(unittest.TestCase):
    def test_algebra(self):
        rng=np.random.default_rng(3)
        full=rank=()
        expected=np.zeros(14)
        w=rng.normal(size=14)
        for n in (17,30):
            x=rng.normal(size=(n,14))
            u=rng.normal(size=14)
            expected+=x.T@(x@w-x@u)/n
            full=r.merge(full,x,u,0)
            rank=r.merge(rank,x,u,14)
            low=r.merge((),x,u,7)
            U=low[0]
            g=x.T@(x@w-x@u)/n
            np.testing.assert_allclose(r.penalty('Rank7',low,w,1),U@(U.T@g),atol=1e-12)
        for name,state in [('Full',full),('Rank7',rank)]:
            np.testing.assert_allclose(r.penalty(name,state,w,2),expected/2,atol=1e-12)

    def test_replay(self):
        train=[entry[1] for entry in r.data(147)]
        state=()
        for j,(x,y,_,i) in enumerate(train[:2]):
            state=r.replay(state,x,np.ones(14)*j,i)
        x=np.c_[state[0],np.ones(8)]
        np.testing.assert_allclose(state[1],np.r_[np.zeros(4),x[4:].sum(1)])
        np.testing.assert_allclose(r.penalty('Replay',state,np.zeros(14),2),-x.T@state[1]/8)
        self.assertEqual(sum(z.nbytes for z in state),896)

    def test_leakage(self):
        x=np.random.default_rng(7).normal(size=(40,15))
        i,j=np.arange(30),np.arange(30,40)
        a=r.prepare(x,i,j)[0]
        x[j]*=100
        np.testing.assert_array_equal(a,r.prepare(x,i,j)[0])

    def test_results(self):
        d=a.d
        self.assertEqual(len(d),12*6*4*6)
        self.assertTrue((d.bytes==d.method.map(r.sizes)).all())
        self.assertTrue((d.cpu_s.notna()==d.current).all())
        self.assertEqual(d[d.step==1].groupby(['seed','task']).acc.nunique().max(),1)
        self.assertEqual(len(a.old),576)
        self.assertEqual(len(a.new),576)

if __name__=='__main__':
    unittest.main()
