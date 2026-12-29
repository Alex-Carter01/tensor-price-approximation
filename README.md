# Euclidean tensor price and finite-rank approximation

**Alexander Carter** · Independent Researcher · [ORCID](https://orcid.org/0009-0003-2822-6044) · [Email](mailto:alexjcarter@gmail.com)

[Read the preprint](paper/paper.pdf) · [Findings](FINDINGS.md) · [Data dictionary](research/README.md) · [Citation](CITATION.cff)

How much information does a small tensor network have to discard? For products of shared bits on a chain at bond dimension two, the best approximation keeps some shared bits whole and projects the others onto their larger component. We prove this for every chain length, group size and strength, with a [Lean 4 proof](lean/) for real tensors. It fails at bond dimension four.

Price does not determine the loss. Two targets can have the same Euclidean price, entropy-weighted price and cut ranks, yet their best squared approximation errors can differ by an arbitrarily large factor. The difference comes from which shared bit crosses a congested cut.

This repository accompanies revision 4 of the preprint. It contains the eight-site constructions, implementation, original and expanded experiments, per-run results, and LaTeX source. The working paper has not been peer reviewed. OpenAI ChatGPT Astra 6.3 assisted with mathematical derivations, experimental code setup, and collaborated on manuscript drafting. The results of revisions 1–3 were manually reviewed and finalized. Anthropic Claude Opus 5.6 derived and formalized the revision 4 additions (§4) and drafted the related text. Lean checks the formal version of Theorem 1. Author review of the other additions is pending. Independent verification is welcome.

## Results at a glance

We tested 875 target specifications on chains and balanced trees at bond dimensions two and four. Rational lower and upper bounds agree on 3,098 of 3,500 cases. The product bound in §7.2 raises this to 3,183. Theorems 1 and 2 raise it to **3,413 (97.5%)**, including every rank-two chain case, and leave 87 open. The table below retains the original single-cut criterion.

| Method | Mean squared error, all cases | Mean excess over certified optimum, 3,098 cases |
| --- | ---: | ---: |
| TT-SVD or hierarchical SVD | 0.27538 | 0.01442 |
| Alternating least squares, 10 sweeps | 0.27548 | 0.01301 |
| Adam, 400 steps | 0.30454 | 0.03826 |

On the 3,183 cases certified by the product bound, mean excesses are 0.01564 for direct SVD, 0.01276 for ALS and 0.03774 for Adam. On all 3,413 they are 0.01460, 0.01505 and 0.04457, so ALS no longer has the smaller mean excess. At ties, different bases can lead to different final SVD losses. Equal weighting by family reverses the all-case ordering of SVD and ALS. See [sensitivity results](research/extension.txt).

![Comparison of mean squared error for seven placement policies on chains and trees](paper/selection.png)

Each of 385 mixed targets was placed in 24 candidate orders on both networks. Shorter bars represent lower errors. The spectral selectors require information about the target. These CPU experiments measure approximation error, not hardware throughput or LLM performance.

## Verify the published results

Use Python 3.12 and GNU Make. The archived run used Python 3.12.16. No GPU is required.

```bash
git clone https://github.com/Alex-Carter01/tensor-price-approximation.git
cd tensor-price-approximation
python3 -m venv .venv
source .venv/bin/activate
make install
make verify
```

Verification checks the data hashes, both tied SVD paths, the product bound, the rank-two certificates, the rank-four example, the 30 local least-squares problems and rational certificates. It recomputes the placement experiment in a temporary directory and compares the outputs to the archived tables. It does not retrain the models.

## Reproduce the experiments

Run these targets in a separate working copy. The full run overwrites working result tables. Use the untouched checkout for checksum verification. Numerical trajectories and SVD bases can vary across platforms.

| Command | Action |
| --- | --- |
| `make test` | Check local ALS solves against explicit design matrices |
| `make reproduce` | Rerun the original study, eight CPU fitting jobs, placement experiment and checks |
| `make figures` | Rebuild the manuscript's vector figures |
| `make paper` | Compile the manuscript with pdfLaTeX and TeX Live |
| `make lean` | Check the formal proof of Theorem 1 (see [lean/](lean/README.md)) |

See [reproduction notes](research/README.md) for dependencies, seeds, cut order and file conventions.

## Explore the evidence

- [Formal proof of Theorem 1](lean/README.md)
- [Rank-two certificates and rank-four example](research/peel.py), [case-level results](research/peel.csv) and [summary](research/peel.txt)
- [Product bound and tie tests](research/extension.py) and [case-level witnesses](research/extension.csv)
- [Version history](CHANGELOG.md)

- [Exact examples](research/examples.csv) and [certificate implementation](research/verify.py)
- [Case-level results](research/cases.csv) and [numerical summary](research/results.txt)
- [Placement choices](research/selection.csv) and [all candidate results](research/placement.csv)
- [Fitting implementation](research/experiment.py) and [placement implementation](research/placement.py)
- [Original line and digit study](research/v1/) and [rerun](research/repro/)

## Cite this work

Alexander Carter. *Euclidean tensor price and finite-rank approximation*. Preprint, revision 4, December 2026. [Companion software and results](https://github.com/Alex-Carter01/tensor-price-approximation).
