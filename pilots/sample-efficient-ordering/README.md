# Selecting tensor orders from a small sample

Alexander Carter · Independent Researcher · 18 December 2026 · Exploratory pilot

[Open the PDF](Sample-Efficient-Ordering.pdf)

Can a small sample tell us which tensor ordering to use before we pay for a full decomposition? In two synthetic families, reading 8.78% of the entries for selection cut the cost of the search and improved on a random ordering.

## What a wrong order costs

We compared 12 candidate orders of the same six-dimensional array. Regret is the selected order’s relative squared reconstruction error minus the lowest error among those 12. Zero means the selector chose a best candidate. Lower is better.

| Policy | Noisy tensor trains | Overlapping interactions |
| --- | ---: | ---: |
| Uniform choice | 0.19702 | 0.03013 |
| 4 levels per mode | 0.02217 | 0.00529 |
| All entries | 0.01244 | 0.00472 |

The four-level rule lowered mean regret by 0.17484 and 0.02484 versus uniform choice. Paired 95% bootstrap intervals for these gains were [0.1242, 0.2315] and [0.0170, 0.0335], respectively, conditional on a single candidate pool.

## Time to select and decompose

| Policy | Entries for scoring | Train, ms | Overlap, ms |
| --- | ---: | ---: | ---: |
| Uniform choice | 0 | 2.39 | 2.39 |
| 3 levels per mode | 729 | 4.43 | 3.49 |
| 4 levels per mode | 4,096 | 6.07 | 5.77 |
| 5 levels per mode | 15,625 | 15.32 | 14.70 |
| Full spectral tails | 46,656 | 43.74 | 42.97 |
| Try all 12 decompositions | 46,656 unique | 31.65 | 31.61 |

These in-memory CPU totals include one final decomposition except for exhaustive search, which retains the best of 12. Uniform choice was fastest. Full spectral scoring cost more than simply trying every candidate. The final factorization still requires dense access.

## How the sample was used

## A shared grid for all candidates

Each of six modes has six coordinates. We sampled a random subset of coordinates without replacement in each mode, then read their Cartesian product once. Four levels yield 4⁶ = 4,096 values. All 12 candidate orders see exactly that same grid.

For each order, flatten at every prefix cut. Sum the squared singular values beyond rank three across cuts of the sampled tensor. Pick the smallest sum, breaking ties by candidate order. Repeated cuts and complements share a cached score. Only after the choice is frozen does dense TT-SVD measure reconstruction error.

## What the comparison controls

We drew 20 noisy rank-three tensor trains with Gaussian noise at 5% of signal RMS and 20 sums of overlapping three-mode Gaussian interactions. All had randomly permuted modes. Candidate seed 39 was fixed. Target seeds were 100–119 and 200–219. Samples used those seeds plus 3,000. The analysis resampled whole targets 5,000 times.

The four-level grid was the prespecified focus. Its mean regret exceeded full scoring by 0.00974 for noisy trains and 0.00057 for overlaps. The intervals for both differences included zero. This does not establish equivalence. Shared CPU load, one timing per candidate and fixed evaluation order limit timing claims.

## A failure case worth keeping

A deliberately concentrated slice fell outside the observed grid. Even five levels saw only zeros. Every score tied and the first candidate incurred 0.00689 regret. The method can miss structure entirely. More samples also failed to improve average regret monotonically on noisy trains.

Next, compare multiple independent grids with a time-matched random search over full TT-SVDs. Vary signal concentration and mode size, then report upper-tail regret and actual data-access latency.

## Sources and disclosure

- [Oseledets (2011) • Tensor-Train Decomposition](https://doi.org/10.1137/090752286)
- [Tichavský and Straka (2025) • Optimizing the Order of Modes in Tensor Train Decomposition](https://dspace.zcu.cz/items/24ebd090-4a91-4e0c-ab64-3fc7c6eedf0b)

OpenAI ChatGPT agents designed and ran this exploratory pilot and drafted the report. The results have not undergone independent replication.

