"""Revision 3. Recompute exact disjoint-side certificates and SVD sensitivity."""
from fractions import Fraction
import numpy as np
import pandas as pd
from dense import I, cuts, split, spectrum, specs, rotate, vector, angles, direct, idx


def product_bound(groups, strengths, tree, rank):
    """A side consumes every group it touches, including unsplit groups."""
    choices = []
    for cut in cuts[tree]:
        probs = [strengths[j] for j in split(groups, cut)]
        tail = sum(spectrum(probs)[rank:])
        if not tail:
            continue
        for side in (set(cut), set(I).difference(cut)):
            touched = {j for j, group in enumerate(groups) if side.intersection(group)}
            choices.append((''.join(map(str, sorted(side))), touched, 1-tail))

    def feasible(start, used):
        yield Fraction(1), ()
        for j in range(start, len(choices)):
            side, touched, retained = choices[j]
            if used.isdisjoint(touched):
                for mass, sides in feasible(j+1, used | touched):
                    yield retained * mass, (side,) + sides

    mass, witness = min(feasible(0, set()))
    return 1-mass, ' '.join(witness)


def check_ties():
    # In order 24,57,36,01 the mask records which groups remain intact.
    groups = ((2,4), (5,7), (3,6), (0,1))
    y = vector(groups, [.5]*4)
    for masks, expected in [([15,15,15,11,11,11,11], .5),
                            ([15,15,15,14,14,10,10], .75)]:
        x = y
        for cut, mask in zip(cuts[0], masks, strict=True):
            z = vector(groups, [.5]*4, mask)
            tail = np.linalg.svd(x[idx(cut)], compute_uv=False)[2:]
            assert np.linalg.matrix_rank(z[idx(cut)]) <= 2
            assert abs(tail @ tail - np.sum((z-x)**2)) < 1e-12
            x = z
        assert abs(np.sum((x-y)**2)-expected) < 1e-12


def main():
    check_ties()
    cases = pd.read_csv('cases.csv', dtype={'lo':str,'hi':str})
    inputs = {(g,i):(m, [Fraction(str(q)) for q in p], rotate(vector(m,p),m,angles))
              for g,i,_,m,p in specs()}
    keys = ['group','tree','r','id']
    assert len(cases)==3500 and not cases.duplicated(keys).any()
    rows = []
    for row in cases.itertuples():
        m, p, y = inputs[row.group, row.id]
        lower, sides = product_bound(m,p,row.tree,row.r)
        lo, hi = Fraction(row.lo), Fraction(row.hi)
        assert lo <= lower <= hi
        x = direct(y,row.tree,row.r)
        loss = (x-y) @ (x-y)
        assert float(lower)-1e-8 <= loss <= row.tail_sum+1e-8
        assert all(np.linalg.matrix_rank(x[idx(c)],tol=1e-10)<=row.r for c in cuts[row.tree])
        rows.append((str(lower),sides,lower>lo,lower==hi,loss,abs(loss-row.svd)))
    extra = pd.DataFrame(rows,columns=['product_lo','sides','improved','certified','dense','difference'])
    data = pd.concat([cases,extra],axis=1)
    data[keys+['lo','hi']+list(extra.columns)].to_csv('extension.csv',index=False)
    assert extra.certified.sum()==3183 and extra.improved.sum()==124
    assert data.query('certified and exact==0').groupby('tree').size().to_dict()=={0:23,1:62}
    paired = data.set_index(['group','id','r','tree'])
    L = paired.product_lo.map(Fraction).unstack('tree')
    U = paired.hi.map(Fraction).unstack('tree')
    wins = [sum(U[t]<L[1-t]) for t in (0,1)]
    assert wins==[43,292]
    print('Certified',sum(extra.certified),'open',sum(~extra.certified),'wins',wins)
    print('Mean lower bound',float(sum(extra.product_lo.map(Fraction))/len(data)))
    print('Direct differences over 1e-8',sum(extra.difference>1e-8),'max',extra.difference.max())
    print(data.groupby(data.cond=='equal')[['svd','dense','als10','loss400']].mean().reset_index().rename(columns={'cond':'fair'}).to_string(index=False))
    print('Equal family weights',data.groupby('group')[['svd','als10']].mean().mean().to_dict())
    closed = data[data.certified]
    print('Extended mean excess',closed[['svd','als10','loss400']].mean()-closed['drop'].mean())


if __name__ == '__main__':
    main()
