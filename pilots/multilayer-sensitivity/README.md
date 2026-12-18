# Multilayer sensitivity in low-rank compression

Alexander Carter · Independent Researcher · 18 December 2026

[Read the two-page report](Multilayer-Sensitivity.pdf) · [Pre-fit protocol](protocol.md)

**Result.** On ten overlapping splits of scikit-learn digits, propagating local preactivation errors through the downstream network passed the directional criterion for ranking held-out squared centered logit displacement. Mean paired Spearman gains after averaging budgets within seed were +0.195 over weight error (SD 0.039) and +0.495 over local error (SD 0.027). Both gains were positive in every seed average. Cross terms added little. Joint minus weight loss regret averaged +0.0005 nats per image (SD 0.0062). The result supports distortion ranking. It gives no clear reason to choose the deployment model by that score.

|Score|Distortion rho|Loss rho|Loss regret|
|---|---:|---:|---:|
|Weight|0.776|0.625|0.0188|
|Local|0.476|0.279|0.0204|
|Separate Jacobians|0.972|0.756|0.0194|
|Joint Jacobian|0.971|0.751|0.0193|
|Calibration loss|0.723|0.660|0.0595|

These are equal means across seed and budget, with correlation and test cross-entropy regret computed inside each full candidate pool. Dense mean test loss was 0.2259 and accuracy 96.56%. Neither candidates nor splits give independent replications.

## Design

We fitted two tanh hidden layers of width 64 using L-BFGS. We changed either or both hidden matrices. Each dense matrix costs 32 units and each factored matrix costs its rank in units of 128 parameters. Biases and the output matrix add 778 coefficients. At budgets 40 and 48 the pools contain 65 and 45 candidates respectively. Variant 0 uses exact truncated SVD and variants 1–4 use randomized SVD with two oversamples and zero power iterations. Only the direct calibration loss uses calibration labels to score candidates. Models were reconstructed densely without retraining or speed benchmarking.

Central differences matched propagated derivatives to relative error below 5e-10. At budget 40 the median relative linearization residual for joint compression grew from 5.1% at a tenth step to 43.9% at full change. Single-layer residuals reached 54.6%. Splitting compression across layers also changes the size of each perturbation.

[Hsu et al.](https://arxiv.org/abs/2207.00112) introduced Fisher-weighted SVD. [Li et al.](https://arxiv.org/abs/2102.05426) investigated cross-layer dependencies in quantization. This exploratory comparison scores fixed candidates. Next, compare paired regret against weight error across independent datasets at matched search cost, varying calibration size and separating exact from randomized SVD.

## Reproduce

In an isolated copy with Python 3.12.16, run the following commands. The pilot replaces CSVs and environment.json. The report script typesets the archived numerical text. Verify it against updated CSVs if changing the experiment.

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 reportlab==4.4.10
    python -B pilot.py
    python -B tests.py
    python -B report.py

The pilot sets one BLAS thread before imports. The digits data ship with scikit-learn. See environment.json for runtime details and the SHA-256 digest of frozen.csv. Numerical differences across libraries or hardware can affect optimization.

- frozen.csv stores the full-pool minima before test scoring. Join to cases.csv by seed, budget and zero-based candidate.
- cases.csv records ranks, variant, scores and held-out results. Columns fd, tenth and residual are calibration relative norm errors for central differences, 10% and full change. The dense sentinel rank is 32. Distortion is dist.
- summary.csv reports full-pool and exploratory subgroup results by seed, budget and method. Subgroup minima were computed after test scoring using calibration scores only. Regret compares with the minimum test loss in that same pool.
- tests.py checks splits, threads, digest, budgets, derivatives, frozen choices, correlations and regret.

OpenAI Codex designed and executed this pilot and drafted the report. Independent verification remains open.

### Files on this branch

The scripts regenerate the full candidate tables locally. Run the experiment before running the results checks. Large generated CSVs are omitted from Git.
