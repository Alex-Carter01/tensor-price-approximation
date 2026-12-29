# Euclidean tensor price and finite-rank approximation
**Findings from revision 4 · 28 December 2026 · Not peer reviewed**

A scalar price can help choose a layout when the geometry follows the network. It cannot reliably determine how much error a constrained network must incur. The cut spectra give stronger information.

## The optimal error at bond dimension two

On a chain of any length, the best approximation of bond dimension two keeps a set of shared bits whole and projects the others onto their larger component. This holds for every group size and every strength up to one half. The proof sweeps along the chain and is formalized in Lean for real tensors. It fails at bond dimension four: three equal pairs crossing one cut have optimal error 3p²−2p³, while the best choice of whole groups costs p. On trees we have a certificate that covers many cases, and the general question is open.

## Four questions

1. **Can equal prices hide arbitrarily different errors?** Yes, in ratio. At bond dimension two, put triples on sites 012 and 456, and a balanced pair on 37. Give the triples strengths ε and 0.05, then exchange them. Only 456 overlaps the pair in chain order. The optimal squared errors are exactly 0.05 and ε. This remains true for every positive ε below 0.05. Normalized absolute errors stay bounded.
2. **Does entropy weighting fix this?** No. The two triples are translations on the line, rectangular grid and cube used in Proposition 2. Their exchange preserves the weighted score, all cut ranks and summed chain entropy. Individual cut spectra change. No predictor using only these joint summaries has a uniform multiplicative guarantee.
3. **What part of the spectrum matters?** At each cut, add the squared singular values beyond the allowed rank. The largest such tail is unavoidable. If discarding one component relieves several cuts, paying for it once can suffice. The sum of tails is a constructive upper bound and can double-count losses.
4. **When does price bound error?** For disjoint groups on a unit chain, the peak number of crossing groups lies between the ceiling of price divided by the number of cuts and the floor of its square root. A sufficiently low price guarantees exact fit. A lower bound on component strength can turn a high price into a positive minimum error. With equal strengths, these tests identified 425 of 639 positive-error chain cases and 48 of 131 zero-error cases. The coarse grid and cube versions resolved none.

## What was run

The original 3,150 training records and 300 classification records were reproduced byte for byte with the original code and environment. The expanded study uses 875 specifications, two networks and two rank caps. Each of the 3,500 cases has one direct fit and five matched starts each for ALS and Adam. The original pair-chain cases overlap the expanded study.

| Method | Mean loss, all 3,500 | Mean excess, 3,098 certified | Mean loss, 808 with zero optimum |
|---|---:|---:|---:|
| TT-SVD or hierarchical SVD | 0.27538 | 0.01442 | 0.00000 |
| ALS, 10 sweeps | 0.27548 | 0.01301 | 0.00088 |
| Adam, 400 steps | 0.30454 | 0.03826 | 0.02736 |

Loss means squared error on a complete unit-norm tensor. A factor-aware projection averaged 0.26063 and the mean lower bound was 0.25060. The two certificates coincide in 3,098 cases (88.5%). Requiring selected cut sides to touch separate generating groups lets us multiply their retained masses. This raises the mean lower bound to 0.25383 and certifies 3,183 cases. Theorems 1 and 2 raise the count to 3,413 and the mean lower bound to 0.25491, leaving 80 equal-strength tree cases at rank two and 7 chain cases at rank four. On the 3,183 3,183 cases the direct, ALS and Adam excesses are 0.01564, 0.01276 and 0.03774. On all 3,413 they are 0.01460, 0.01505 and 0.04457. The optimizer comparison uses fixed budgets and does not measure speed. The smaller mean excess for ALS holds on the first two certified subsets and not on the third.

Among 1,750 comparisons, bounds establish strictly lower optimal error for the tree in 292 and for the chain in 37 under the single-cut test. The product bound raises the chain count to 43 and leaves the tree count unchanged. With the theorems the counts are 298 and 75. An overlap of bounds is inconclusive. At rank four only the central tree cut can bind. This is one reason to avoid extrapolating the tree result to larger tensors.

## Sensitivity

Dense projections changed 833 of 3,500 archived direct losses by more than 1e-8. All differences above threshold occurred on fair targets. For chain pair ID 4 at rank two, equally valid local SVD choices give losses of 0.5 and 0.75. Equal weighting of families changes direct and ALS means to 0.27395 and 0.27264. The ordering therefore depends on aggregation.

## Choosing placements

For each of 385 mixed targets and both networks, we tested 24 common random orders at rank two, giving 18,480 direct decompositions. On multipartite chains the uniform mean error was 0.09162. Choosing by grid, cube or line price gave 0.07996, 0.07639 and 0.03253. Weighted line price gave 0.01604. The sum of cut tails gave 0.01144, close to the best available 0.01121. The spectral selectors use known factors. Changing coordinates alone leaves a given network's loss unchanged.

## Interpretation

The results are strongest as an exact theorem for rank-two chains, a mathematical counterexample and a small benchmark. It does not show that Euclidean price improves LLM training, hardware placement or generalization. Digit classification still yielded a weak entropy correlation of 0.194. The next practical test would estimate cut tails using a limited sample, then compare the achieved error and total selection cost on unseen tensors. Lean checks Theorem 1 for real tensors. Independent review of the other proofs and the implementation remains outstanding.
