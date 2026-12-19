# Matched replay on permuted digits

Read Matched-Replay.pdf for the three-page report and protocol.md for the design fixed before the matched runs. At λ = 0.01, R16 improved old CE and accuracy over Log64 on average, passing the primary comparison on 7/10 seeds. Log86 nearly erased the CE difference. These repeated splits are descriptive.

Use Python 3.12 with DejaVu Sans, Sans Bold and Serif installed in /usr/share/fonts/truetype/dejavu. From this directory run

```sh
python -m pip install -r requirements.txt
python -B run.py
python -B tests.py
python -B summarize.py
python -B report.py
```

Skip run.py to use the included data. It replaces the run CSVs and environment files. Tests check explicit historical gradients, priority selection, frozen targets, pixel recovery and result dimensions. Training checks array bytes at every task boundary. Single-threaded process timings vary. The PDF reads both tables from the summary files and contains fixed interpretation of the delivered run.

- controls.csv and others.csv have test outcomes after every task, accuracy as fractions. The two original controls were cross-checked against the reference, matching accuracy exactly and CE within 2e−15.
- cost.csv gives persistent numeric bytes and process seconds by run. KL64 and Log64 use 64 extra rows per update after task one, Log86 uses 86. Full applies a 65 × 65 matrix to the weights. R16 projects into 16 dimensions and back, with an eigendecomposition at task boundaries.
- paired.csv uses accuracy in percent, differences in percentage points, CE in nats. A method suffix indicates subtraction of that comparator on the same seed and, for squared losses, strength. Missing contrasts for the controls are inapplicable. Guard and joint follow protocol.md. Advantage means both old measures beat Log64 with acquisition preserved.
- summary.csv reports means, pass fractions and paired sample standard deviations. Compare unrounded values for guard decisions. environment.json records the runtime and thread pools.

Related papers are [Buzzega et al.](https://proceedings.neurips.cc/paper/2020/hash/b704ea2c39778f07c617f6b7ce480e9e-Abstract.html) and [Heckel](https://proceedings.mlr.press/v151/heckel22a.html).

## Mathematical context

For fixed features the full historical squared-logit term has the [RegMean normal equations](https://openreview.net/pdf?id=FCnohuR6AnM) with task-normalized Gram matrices. Here it acts as a penalty alongside current cross-entropy. The online projection is approximate. The historical agent handoff refers to the original pilot workspace. All files required to reproduce this study are in this directory.

See [Precision-Check.md](Precision-Check.md) for a separate exploratory comparison of packed full moments and FP32 rank 32 at the same budget ceiling.
