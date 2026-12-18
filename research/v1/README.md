# Does exact tensor price track approximation loss?

Exploratory CPU study, December 17, 2026. Run with Python 3.12.16 in a fresh directory.

    python -m pip install -r requirements.txt
    python train.py
    python digits.py
    python analyze.py > summary.txt

The included CSVs allow analysis without retraining. Read digit orders as strings to retain leading zeros. Numerical differences can occur across BLAS implementations. No GPU, power or wall-time claims.

## Motivation

OpenAI's [Euclidean prices theorem](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex) prices a binary wire by endpoint distance. Products on disjoint pairs add in log price. Any invertible real two-by-two matrix is a binary identity wire up to invertible local maps, so its exact price ignores its conditioning. Earlier [entanglement ordering work](https://doi.org/10.1002/qua.24898) already studies distances weighted by mutual information. This pilot compares the two under a controlled reassignment of strengths. Priority is unverified.

## Exact benchmark

Each target is the product of four real matrices evaluated on disjoint pairs of binary inputs. Each matrix has singular values sqrt(1-p) and sqrt(p) with random fixed left and right rotations. All targets have unit Frobenius norm. All 105 perfect matchings are used once per setting, with one fixed random assignment of pair labels per matching. This does not exhaust label permutations. Equal uses p = (.5,.5,.5,.5), mixed uses (.5,.3,.05,.005) and reverse flips that vector while retaining rotations. Positions are 0 through 7. For example 03 means the first and fourth inputs are paired.

The student multiplies eight learned matrices indexed by the corresponding input bit, with scalar endpoints and internal dimension r = 2 or 4. This is a tensor train, equivalent to a multilinear network on one-hot features. All 256 outputs train together for 400 full-batch Adam steps at 0.03, minimizing half the summed squared error. Reported loss is relative squared error, twice the objective. The five initializations are shared across layouts within each rank. The synthetic experiment measures fit, with no test split. The code checks sample gradients by finite differences and verifies cut spectra and loss bounds. Dense operation shapes are identical within rank. Training is vectorized across independent fits.

Price sums pair lengths on the line. Chord uses a regular octagon of unit side instead. On the line each edge contributes once per crossed cut, so price equals the sum of crossing counts. Peak is the maximum count. Each cut has matrix rank 2 raised to that count, whereas the student permits at most r. Weighted sums length times binary entropy H2(p), equivalent here to summing entropies of squared normalized singular values over cuts. Bound is the largest discarded squared singular mass beyond r at any single cut, a lower bound by optimal matrix approximation. Sum_tail adds these masses. These are target-aware diagnostics.

Spearman correlations with final loss after averaging seeds within layout are below.

| Rank | Strength | Price | Weighted | Peak | Bound |
|---|---|---:|---:|---:|---:|
| 2 | Equal | .835 | .835 | .849 | .849 |
| 2 | Mixed | .594 | .812 | .544 | .720 |
| 2 | Reverse | .564 | .803 | .518 | .741 |
| 4 | Equal | .895 | .895 | .913 | .914 |
| 4 | Mixed | .766 | .798 | .797 | .849 |
| 4 | Reverse | .863 | .834 | .833 | .891 |

At fixed price the median absolute mixed-to-reverse change in loss was .1915 at rank 2 and .0366 at rank 4. Changes in weighted score correlated with signed loss changes at .872 and .613 respectively. At rank 2 and equal strengths, restricting to the 54 layouts with peak 3 reduced the price correlation to .295. No independent advantage over ordinary cut statistics is established.

## Real-data check

Scikit-learn digits, stratified split 1,347 training and 450 test examples, pixel values divided by 16 and centered using training means. A bias-free linear softmax classifier represents its 64 by 10 weights as six binary tensor-train cores of width 4 and a class head. Each order permutes the six bits of the pixel address, with the inverse applied when mapping weights back to image coordinates. We used 60 distinct random orders, five matched starts, 150 full-batch Adam updates at 0.03. The third panel uses a different predictor because the rank score was constant.

We formed a proxy target from the ten centered training class means and unfolded it after each address bit. Logrank sums log2 numerical ranks (threshold 1e-10). This reproduces line price for the paired benchmark, but is only a proxy here. Entropy sums base-two entropies of normalized squared singular values. Tail and max_tail use discarded masses as above. These statistics do not bound classification loss. Test cross-entropy in nats ranged from .372 to .537 over seed-averaged orders. Logrank was constant at 17.340, so its correlation is undefined. Entropy gave rho .194, ranging from -.104 to .183 across individual starts. Mean accuracy was 87.16%.

These are descriptive comparisons, with shared tasks and seeds, one real data split and no confirmatory inference. The synthetic correlations reflect a deliberately aligned architecture. A prospective test should freeze the scoring rule, select layouts using training data alone and compare held-out loss against random and spectral baselines on several independent tasks.

Run python check.py after extracting the archive to reproduce the additional seed checks. The first row per condition gives price, weighted, peak, maximum tail and summed tail correlations. The following rows give mixed-minus-reverse correlations for weighted, maximum tail and summed tail, followed by the count of zero weighted differences. None means seed-averaged, then seeds 0 through 4. This check rounds differences to ten decimal places before ranking. The original analysis used raw differences, so the last digit may differ.
