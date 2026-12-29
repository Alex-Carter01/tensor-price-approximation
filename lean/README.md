# Lean proof of Theorem 1

`ChainRankTwo.isLeast_error` in [ChainRankTwo/Main.lean](ChainRankTwo/Main.lean) proves that, for a product of shared bits on a chain, the least squared error at bond dimension two is attained and equals the least loss from keeping whole groups.

## What the statement says

- `target p g` is the product of shared bits. Site `i` belongs to group `g i`, and `p e` in [0, 1/2] is the strength of group `e`. `target_bits`, `target_eq_zero` and `target_norm` confirm its entries and unit norm.
- `Feasible X` says that every prefix unfolding of the real tensor `X` has rank at most two. `unfold` repeats some rows and columns, which does not change the rank.
- `Keepable g S` says that at most one group of `S` crosses each cut, and `loss p S` is `1 - ∏ e ∉ S, (1 - p e)`.
- `isLeast_error` holds for any number of sites and any group sizes. Its only hypotheses are the range of `p` and that every group has a site.

## What it does not cover

Complex tensors, Theorem 2 (trees), the rank-four example and the numerical results are not formalized. The equivalence between these rank conditions and an explicit tensor-train factorization is the standard result cited in the paper, and is not restated here.

## Files

| File | Content |
| --- | --- |
| `KyFan.lean` | The rank-two trace inequality of step (d) |
| `Weight.lean` | The recursion for the best set of groups |
| `Frame.lean` | Unfoldings and the nested two-dimensional spaces |
| `Coherent.lean` | The vectors `y_s` and the superposition step |
| `Sweep.lean` | The induction along the chain |
| `Main.lean` | The target, both bounds and the final theorem |

## Check it

Install [elan](https://github.com/leanprover/elan). The toolchain and Mathlib version are pinned to v4.37.0. The Mathlib cache needs about 8 GB.

```bash
lake exe cache get
lake build
lake env lean Axioms.lean
```

The last command should list only `propext`, `Classical.choice` and `Quot.sound`.
