# Additional check of storage precision

This exploratory check was added separately from the agent's fixed design and PDF. Reproduce with `python precision.py` from this directory after installing requirements. Precision changes only at task boundaries. Computation and decoded workspace use double precision. Costs exclude the shared model and workspace. All methods use the same ten split seeds, stream and 0.01 penalty as the main squared-loss comparison.

| Persistent state | Bytes | Old accuracy | Old CE | New accuracy | New CE |
|---|---:|---:|---:|---:|---:|
| Rank 16, FP64 | 9,728 | 37.02% | 2.26355 | 93.26% | 0.24932 |
| Rank 32, FP32 | 9,728 | 39.10% | 2.04844 | 93.17% | 0.25553 |
| Packed full Gram and FP32 cross-moment | 9,035 | 39.62% | 1.96655 | 93.19% | 0.25966 |
| Full two dense arrays, FP64 | 39,000 | 39.62% | 1.96655 | 93.19% | 0.25966 |

A fair byte comparison should let all methods change precision. In this small problem rank truncation is avoidable. Multiply the input and intercept by 16 to get integers from 0 through 16. Every entry of the cumulative integer Gram is bounded by 10 × 1,077 × 256 = 2,757,120, below 2²⁴. The 2,145 upper-triangle entries need 6,435 bytes at three bytes each. The 65 × 10 cross-moment adds 2,600 bytes at FP32. Decode the Gram by symmetry and divide by 256 × 1,077 to recover the sum of task means. The cross-moment is approximate. Assertions verify every packed Gram round trip.

The two full versions agreed on accuracy to CSV precision across all 190 recorded evaluations. Their maximum absolute CE difference was below 7 × 10⁻⁸. The packed version's acquisition cost versus Tune was 0.45 percentage points and 0.02923 nats, close to the 0.03 limit. This is a counterexample to needing truncation on this particular benchmark. The storage remains quadratic in feature width. The encoding depends on bounded, discretized inputs, a fixed horizon and equal task sizes. No comparable claim follows for unbounded hidden activations.
