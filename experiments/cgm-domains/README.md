# Domains and tasks

A descriptive comparison of one binary head across three unrelated datasets. See PLAN.md for the design written before evaluation and Domains-and-Tasks.pdf for the report. The earlier permuted-digits experiment provides optimization and evaluation conventions. This study replaces its stream and controls.

Run in this directory with Python 3.12. The datasets ship with scikit-learn.

```sh
python -m pip install -r requirements.txt
python -B run.py
python -B test.py
python -B analysis.py
python -B report.py
```

The run replaces results.csv and environment.json. Report tables read the CSV. Narrative text describes the recorded run. Time may vary. The four tests cover moment gradients and projection, replay targets and bytes, training isolation, and result structure.

Each of 1,728 rows gives seed, order (W wine, C breast cancer, D digits), method, 1-based step, evaluated task, accuracy fraction, mean CE in nats, historical payload bytes and process CPU seconds. Timing appears once per fit on the current-task row. Use analysis.py for denominators, paired SD and guard counts. Analysis converts accuracy to percent. Training uses only the current array and declared memory. Offline split preparation, random index generation and evaluation are excluded from timing. Replay selection is a random permutation prefix nested across tasks. No priorities or historical indices persist in the learner.

Shared model state is 14 doubles. Each external adapter uses two length-p input scaling vectors, PCA center and 13 axes, and two length-13 output scaling vectors. This counts the numeric inference representation, excluding redundant fitted attributes. Raw dimensions p are 13, 30 and 64. The adapters are tied to data schemas, so only the head is domain blind. Inputs, batches, split records and test sets belong to the external driver. No past training array is passed to a later fit. A three-task sequence ends after scoring and does not support continued training on task four without a final memory update.

The primary Rank7 advantage was +0.196 percentage points (paired SD 1.875) against replay, with only 5/12 seeds meeting both acquisition limits vs Tune. The mean criterion narrowly passed. This small pilot cannot establish reliable superiority.

Primary references are [Buzzega et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html) and [Heckel (2022)](https://proceedings.mlr.press/v151/heckel22a.html). OpenAI Codex designed, implemented, ran and documented the study for Alexander Carter, Independent Researcher, 18 December 2026.

## Mathematical context

For fixed features the full historical squared-logit term has the [RegMean normal equations](https://openreview.net/pdf?id=FCnohuR6AnM) with task-normalized Gram matrices. Here it acts as a penalty alongside current cross-entropy. The online projection is approximate. The historical agent handoff refers to the original pilot workspace. All files required to reproduce this study are in this directory.
