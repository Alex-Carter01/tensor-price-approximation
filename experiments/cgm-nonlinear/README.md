# Historical logits under feature drift

Alexander Carter · Independent Researcher · 18 December 2026

[Two-page report](Nonlinear-Memory.pdf) · [Prospective protocol](protocol.md) · [Paired results](results.csv)

With a trainable tanh layer, rank-16 head memory reduced old cross-entropy by 0.423 nats relative to fine-tuning (paired SD 0.207). Both new-learning limits held in all ten seeds. Old accuracy still averaged only 28.90%, compared with 59.53% for end-to-end replay and 29.85% when replay gradients stopped before the hidden layer. Each memory used 9,728 persistent numeric bytes. Compute differed. These overlapping splits of a single dataset measure sensitivity to seeds. They do not establish transfer to other datasets.

## Reproduce

In an isolated copy with Python 3.12 run

    python -m pip install -r requirements.txt
    python -B tests.py
    python -B run.py
    python -B tests.py --results
    python -B report.py

The experiment overwrites results.csv and environment.json. It sets one BLAS thread. Timing varies. The report rebuilds tables and prints paired summaries, with prose specific to the supplied run. Tests cover directional derivatives of squared-logit replay for both layers, full-rank equivalence on fixed features, spectral truncation, priority selection, storage and result coverage.

Each CSV row aggregates one seed and method. Old metrics average tasks 1–9 at step 10. New metrics average the current task at steps 2–10. Accuracy and activation drift are fractions, CE in nats. CPU seconds cover all training and memory updates, excluding initial model setup and evaluation. Bytes exclude the common 38,480-byte model and temporary arrays. Fixed freezes hidden weights. Train adapts them. Tune is unregularized. R16 stores recursively compressed moments. Stop and Replay store identical input selections with each model's own fitted logits. Only Replay backpropagates the historical term through the hidden layer on Train.

For zero-based task t and seed s, random streams use 10000s+t for permutations after the identity, 20000s+t for batches with replacement and 30000s+t for priorities. The stratified test split uses s and unused validation uses s+500. The evaluator keeps held-out activations separately. No test results guide training.

[Dark Experience Replay](https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html) motivates logit matching. Here targets are fitted at task ends. [Heckel](https://proceedings.mlr.press/v151/heckel22a.html) studies sketched Jacobian approximations. This empirical comparison uses head feature moments only.

OpenAI Codex designed, ran and tested the study and drafted the report. Human review is pending.

## Mathematical context

For fixed features the full historical squared-logit term has the [RegMean normal equations](https://openreview.net/pdf?id=FCnohuR6AnM) with task-normalized Gram matrices. Here it acts as a penalty alongside current cross-entropy. The online projection is approximate. The historical agent handoff refers to the original pilot workspace. All files required to reproduce this study are in this directory.
