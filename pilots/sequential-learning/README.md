# Sequential learning on permuted digits

Alexander Carter · Independent Researcher · 18 December 2026

[Two-page report](Sequential-Learning.pdf) · [Prospective protocol](protocol.md)

A single linear classifier learned original digits (A), then a fixed pixel permutation (B) in each run. At 600 SGD updates per task, preserving A predictions on a 64-image buffer reduced A test cross-entropy by 0.701 nats versus fine-tuning (paired SD 0.352). Mean B loss increased 0.021 nats and accuracy fell 0.53 percentage points. Both passed the preset limits on means. Only seven of ten runs met both limits individually.

|Method|A loss|A accuracy %|B loss|B accuracy %|
|---|---:|---:|---:|---:|
|Before B / frozen|0.200|95.56|3.583|9.72|
|Fine-tune|1.118|62.44|0.210|95.11|
|Isotropic|0.999|65.75|0.228|95.00|
|Diagonal EWC|0.931|67.92|0.227|94.75|
|Predictive KL|0.418|87.78|0.231|94.58|
|Label replay|0.463|85.58|0.228|94.53|

The two buffer rules evaluate 64 extra A images per step. Both layouts reuse the same images within partitions. Overlapping splits describe sensitivity on one corpus. The comparison cannot isolate geometry from access to old examples. Next compare KL and label replay with matched memory and compute across independent corpora with disjoint writers.

## Reproduce

Use Python 3.12 with packages matching environment.json. In an isolated copy, run

    python -m pip install numpy==2.3.5 pandas==2.2.3 scipy==1.17.0 scikit-learn==1.8.0 reportlab==4.4.10 threadpoolctl
    python -B tests.py
    python -B pilot.py
    python -B tests.py --results
    python -B report.py

The pilot sets one BLAS thread and overwrites validation.csv (all strengths), choices.csv (locked before test), test.csv (selected models by seed) and environment.json. CE uses natural logs and CSV accuracy is a fraction. Frozen is the A endpoint. Tune denotes unconstrained continuation. L2 is isotropic anchoring. The report rebuilds its table and bars from test.csv with fixed explanatory text for this run.

[EWC](https://arxiv.org/abs/1612.00796) motivates the parameter penalty. [Dark Experience Replay](https://arxiv.org/abs/2004.07211) matches stored logits. Here KL matches endpoint probabilities. OpenAI Codex designed and ran this exploratory study, tested outputs and drafted the report. Human verification is pending.
