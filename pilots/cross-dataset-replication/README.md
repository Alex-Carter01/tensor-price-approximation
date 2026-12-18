# Does Fisher selection transfer?

Alexander Carter · Independent Researcher · 18 December 2026

Fisher minimized a training-based quadratic score over the same tensor-train orders available to class-mean entropy. Its mean test cross-entropy was lower in all four new native-layout comparisons, passing the prospective directional rule. Ten overlapping splits describe sensitivity within each corpus.

|Dataset|Cap|Fisher minus entropy, nats ± SD|Fisher accuracy %|Entropy accuracy %|
|---|---:|---:|---:|---:|
|Wine|1|−0.0439 ± 0.0925|54.44|58.61|
|Wine|2|−0.1058 ± 0.1109|60.28|64.44|
|Breast cancer|1|−0.0823 ± 0.0648|95.35|92.28|
|Breast cancer|2|−0.1111 ± 0.0900|95.61|92.72|
|Digits anchor|4|−0.0444 ± 0.0708|71.92|68.22|
|Digits anchor|6|−0.0333 ± 0.0266|92.36|90.75|

Three column shuffles preserved the direction in all 12 new comparisons, with one wine gap shrinking to −0.0020. Exact training predictive KL had the lowest native mean test loss in all four new comparisons. Wine lost accuracy with Fisher relative to entropy. Both budgets restrict wine to a single output direction. Test a rank-two output bond on fresh multiclass datasets next. Digits reuses the earlier data and partitions. See Cross-Dataset-Replication.pdf for all selectors, storage counts, prior work and limitations.

## Reproduce

In a fresh copy on Linux with Python 3.12 and DejaVu fonts under /usr/share/fonts/truetype/dejavu, run the following. The pilot sets one BLAS thread and overwrites the CSVs and environment record. The PDF uses fixed narrative for the reported run.

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 reportlab==4.4.10
    python -B pilot.py
    python -B tests.py
    python -B report.py

protocol.md records prospective decisions. environment.json includes the frozen choices hash. frozen.csv precedes test evaluation. cases.csv gives every order and selected.csv gives seed-level results including the uniform expectation. Layout 0 is native and other values are shuffle seeds. The cap label for tabular data applies only to the first two bonds, with later bonds capped at one. Order strings prefix zero-based binary axes with o. Gap compares test CE with entropy while delta compares with dense. Tests cover recovery, storage, tie handling, binary logits and selected outcomes.

OpenAI Codex adapted Carter’s direct TT digits pilot, ran the study, checked results and drafted the report. No clinical use was assessed.

### Files on this branch

The scripts regenerate the full candidate tables locally. Run the experiment before running the results checks. Large generated CSVs are omitted from Git.
