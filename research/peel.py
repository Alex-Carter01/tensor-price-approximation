"""Revision 4. Exact optimality certificates at bond dimension two (Sections 5 and 6)."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import prod
import numpy as np
import pandas as pd
from dense import I, cuts, split, specs, spectrum, vector, idx

SITES = frozenset(I)


def crossings(groups, tree):
    return {frozenset(c): frozenset(split(groups, c)) for c in cuts[tree]}


def free_side(k, kept):
    """One side of cut k contains no other kept cut (cuts of a tree are nested or disjoint)."""
    def inside(l, side):
        return l < side or SITES - l < side
    others = [l for l in kept if l != k]
    return any(not any(inside(l, side) for l in others) for side in (k, SITES - k))


def peelable(kept, cross, groups):
    """Theorem 2: remove unsplit groups, dominated cuts, then peel one group at an end cut."""
    @lru_cache(None)
    def rec(kept, alive):
        c = {k: cross[k] & alive for k in kept}
        order = sorted(kept, key=sorted)
        for i, k in enumerate(order):
            if any(c[k] < c[l] or (c[k] == c[l] and j < i)
                   for j, l in enumerate(order) if l != k) or not c[k]:
                return rec(kept - {k}, alive)
        if not kept:
            return True
        alive = frozenset().union(*c.values())
        for k in order:
            if free_side(k, kept):
                for a in c[k]:
                    if sum(a in c[l] for l in kept) == 1:
                        return rec(kept, alive - {a}) and rec(kept, alive - c[k])
        return False
    return rec(frozenset(kept), frozenset(groups))


def best_kept(kept, cross, p):
    """Largest squared norm left by a set of whole groups with at most one crossing each cut."""
    m = range(len(p))
    return max(prod((1-p[j] for j in m if j not in s), start=Fraction(1))
               for r in range(len(p)+1) for s in combinations(m, r)
               if all(len(cross[k].intersection(s)) <= 1 for k in kept))


def certificate(groups, p, tree):
    cross = crossings(groups, tree)
    target = best_kept(cross, cross, p)
    for r in range(len(cross), -1, -1):
        for kept in combinations(cross, r):
            if best_kept(kept, cross, p) == target and peelable(kept, cross, range(len(groups))):
                return ' '.join(''.join(map(str, sorted(k))) for k in kept)
    return None


def rank_four_gap():
    """Three groups meet at one cut. Keeping the four patterns with at most one group in state one
    is optimal there and has rank at most four at every other cut. Whole groups cost p."""
    for name, groups, tree in (('chain 05,14,23,67', ((0,5), (1,4), (2,3), (6,7)), 0),
                               ('tree 014,256,37', ((0,1,4), (2,5,6), (3,7)), 1)):
        for p in (Fraction(1,2), Fraction(1,10), Fraction(1,100)):
            probs = [p]*len(groups)
            y = vector(groups, probs)
            x = sum(vector(groups, probs, 1 << j) for j in range(3))
            x = x - 2*vector(groups, probs, 0)
            if len(groups) == 4:  # the uncut pair 67 is kept whole
                x = sum(vector(groups, probs, 8 | 1 << j) for j in range(3))
                x = x - 2*vector(groups, probs, 8)
            assert all(np.linalg.matrix_rank(x[idx(c)], tol=1e-10) <= 4 for c in cuts[tree])
            tails = [sum(spectrum([p]*len(split(groups, c)))[4:]) for c in cuts[tree]]
            optimum = 3*p**2 - 2*p**3
            assert max(tails) == optimum and abs((x-y) @ (x-y) - float(optimum)) < 1e-12
            cross = [set(split(groups, c)) for c in cuts[tree]]
            m = range(len(groups))
            whole = min(1-prod((1-p for j in m if j not in s), start=Fraction(1))
                        for r in range(len(m)+1) for s in combinations(m, r)
                        if all(len(c.intersection(s)) <= 2 for c in cross))
            assert whole == p
            print(f'Rank four, {name}, p={p}: optimum {float(optimum):.6g}, whole groups {float(whole):.6g}')


def main():
    data = pd.read_csv('extension.csv', dtype={'lo':str, 'hi':str, 'product_lo':str, 'sides':str})
    data = data[data.r == 2]
    inputs = {(g,i): (cond, m, [Fraction(str(q)) for q in p]) for g,i,cond,m,p in specs()}
    memo, rows = {}, []
    for row in data.itertuples():
        cond, groups, p = inputs[row.group, row.id]
        found = certificate(groups, p, row.tree)
        cross = crossings(groups, row.tree)
        assert 1-best_kept(cross, cross, p) == Fraction(row.hi)
        rows.append((row.group, row.tree, row.id, cond, row.hi, row.certified, found is not None,
                     '' if found is None else found))
    out = pd.DataFrame(rows, columns=['group','tree','id','cond','hi','product','peel','cuts'])
    out['certified'] = out['product'] | out.peel
    out.to_csv('peel.csv', index=False)
    chain, tree = out[out.tree == 0], out[out.tree == 1]
    assert chain.peel.all() and out.certified.sum() == 1670
    print('Rank-two cases', len(out), 'product', out['product'].sum(), 'peel', out.peel.sum(),
          'either', out.certified.sum(), 'open', (~out.certified).sum())
    print(out.groupby(['group','tree'])[['product','peel','certified']].agg(['sum','size']).to_string())
    print('Open cases by strengths', out[~out.certified].groupby(['group','tree','cond']).size().to_dict())
    full = pd.read_csv('extension.csv', dtype={'lo':str, 'hi':str, 'product_lo':str})
    keys = ['group', 'tree', 'id']
    known = out[out.certified].set_index(keys).index
    closed = [(g,t,i) in known if r == 2 else c for g,t,i,r,c in
              zip(full.group, full.tree, full.id, full.r, full.certified)]
    full['low'] = [Fraction(u if c else l) for c,u,l in zip(closed, full.hi, full.product_lo)]
    full['high'] = full.hi.map(Fraction)
    table = full.set_index(['group','id','r','tree'])
    L, U = table.low.unstack('tree'), table.high.unstack('tree')
    print('Mean lower bound', float(sum(full.low)/len(full)), 'mean upper', float(sum(full.high)/len(full)),
          'chain and tree wins', [int(sum(U[t] < L[1-t])) for t in (0,1)],
          'widest interval', float(max(full.high-full.low)))
    fits = pd.read_csv('cases.csv')
    assert (fits[['group','tree','r','id']].values == full[['group','tree','r','id']].values).all()
    excess = fits.loc[closed, ['svd','als10','loss400']].mean() - fits.loc[closed, 'drop'].mean()
    print('Mean excess on certified cases', excess.round(5).to_dict())
    print('All 3,500 cases certified', sum(closed))
    print('Rank-four cases open', int((~full[full.r == 4].certified).sum()))
    layouts = {(g, m) for g,_,_,m,_ in specs()}
    for g in ('pair', 'triple'):
        some = [m for h,m in layouts if h == g]
        print(g, 'layouts', len(some), 'peelable at all strengths: chain/tree',
              [sum(peelable(crossings(m,t), crossings(m,t), range(len(m))) for m in some)
               for t in (0,1)])
    rank_four_gap()


if __name__ == '__main__':
    main()
