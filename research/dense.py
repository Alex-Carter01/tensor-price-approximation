"""Independent enumeration and dense SVD projections in the full site basis."""
import numpy as np, itertools as it, math
from functools import lru_cache
I = tuple(range(8))

def partitions(s, sizes):
    if not sizes:
        yield ()
        return
    for a in it.combinations(s, sizes[0]):
        if len(set(sizes)) == 1 and s[0] != a[0]:
            continue
        for b in partitions(tuple((i for i in s if i not in a)), sizes[1:]):
            yield ((a,) + b)
rng = np.random.default_rng(147)
pairs = [tuple((m[i] for i in rng.permutation(4))) for m in partitions(I, [2] * 4)]
angles = rng.uniform(0, 6.28, (4, 2))
trips = [(a, b, c) for c, a, b in partitions(I, [2, 3, 3])]
assert len(pairs) == len(set((tuple(sorted(m)) for m in pairs))) == 105 and len(trips) == len(set(trips)) == 280

def specs():
    g = np.random.default_rng(332)
    for j, p in enumerate(([0.5] * 4, [0.5, 0.3, 0.05, 0.005], [0.005, 0.05, 0.3, 0.5])):
        for i, m in enumerate(pairs):
            yield ('pair', 105 * j + i, j, m, p)
    for i, m in enumerate(trips):
        yield ('triple', 2 * i, 0, m, [0.5] * 3)
        yield ('triple', 2 * i + 1, 1, m, g.permutation([0.5, 0.1, 0.01]))
cuts = [[I[:i] for i in range(1, 8)], [I[i:i + 2] for i in range(0, 8, 2)] + [I[:4]]]

@lru_cache(None)
def idx(c):

    def key(x):
        return sum(((x >> 7 - j & 1) << 7 - i for i, j in enumerate(c + tuple((z for z in I if z not in c)))))
    return np.argsort([key(x) for x in range(256)]).reshape(2 ** len(c), -1)

def split(m, c):
    return tuple((i for i, e in enumerate(m) if 0 < len(set(e) & set(c)) < len(e)))

def spectrum(p):
    v = [1]
    for t in p:
        v = [a * b for a in v for b in (1 - t, t)]
    return sorted(v, reverse=True)

def vector(m, p, S=15):
    v = np.zeros(256)
    for b in range(1 << len(m)):
        if b & ~S:
            continue
        bits = [b >> i & 1 for i in range(len(m))]
        k = sum((128 >> j for bit, e in zip(bits, m) if bit for j in e))
        v[k] = math.sqrt(math.prod((t if bit else 1 - t for bit, t in zip(bits, p))))
    return v

def rotate(v, m, A):
    v = v.reshape([2] * 8)
    for e, (a, b) in zip(m, A):
        for i, t in zip(e, [a, b, a + b]):
            z = np.exp(1j * t)
            v = np.moveaxis(np.tensordot([[z.real, -z.imag], [z.imag, z.real]], v, axes=(1, i)), 0, i)
    return v.flatten()

def direct(y, t, r):
    x = y.copy()
    for c in cuts[t]:
        M = x[idx(c)]
        if min(M.shape) <= r:
            continue
        u = np.linalg.svd(M, full_matrices=False)[0][:, :r]
        x[idx(c)] = u @ (u.T @ M)
    return x
