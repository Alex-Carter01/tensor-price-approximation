# Exact predictive KL for tensor-train order selection

Alexander Carter · Independent Researcher · 18 December 2026

[Read the two-page report](Exact-Predictive-KL.pdf). Choosing the tensor-train order by exact dense-to-compressed predictive KL improved held-out cross-entropy under severe compression. Ten paired digits splits per cap gave the following results. Negative gaps favor KL. Units are nats per image.

|Rank cap|KL minus Fisher|KL minus activation|KL minus labeled validation|KL minus class-mean entropy|KL wins / ties / losses vs Fisher|
|---:|---:|---:|---:|---:|---:|
|4|−.047575|−.018272|−.003532|−.091957|8 / 2 / 0|
|6|−.001687|−.001680|−.001092|−.035025|1 / 8 / 1|
|8|+.000025|−.009997|−.002858|−.013030|2 / 7 / 1|

Both directional predictions in [the decision record](protocol.md) held. Cap 8 illustrates why better ranking need not improve the selected model. KL and Fisher averaged .960 and .947 Spearman correlation with test loss there. KL took 270 ms per 720 orders after projection versus 130 ms for Fisher. Dense test loss was .17038 and compression increased it at every cap on average.

This extends the [tensor compression project](https://github.com/Alex-Carter01/tensor-price-approximation). We recomputed all scores, reproducing 14,400 archived candidate rows at caps 4 and 6 within 1e−10 and adding 7,200 at cap 8. The new selector and rank cap reuse the same images. Earlier results motivated the analysis. These overlapping splits provide no independent replication. Next, compare the paired effect across independent corpora at matched storage ratios.

## Reproduction

In a copy of this directory with Python 3.12 and the package versions in environment.json, run the following commands. The study limits numerical libraries to one thread. It overwrites the CSVs and environment record. No external dataset download is required.

    python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 scikit-learn==1.8.0 threadpoolctl
    python -B study.py
    python -B tests.py

The tests independently reselect orders and check both KL scales via centered log moments for the two winners and a probe per split and cap. Optionally pass the earlier pilot directory as the first argument to tests.py to verify cases.csv and selected.csv against the archive. The standalone tests require no archive.

Read order strings as text. frozen.csv records choices before test scoring. cases.csv holds every order and selected.csv includes extra weight-error and uniform baselines. pairs.csv contains the paired contrasts and approximation checks. cost.csv gives partial stage times in seconds with cap 0 indicating shared work. The fixed report text can be typeset with python report.py using ReportLab 4.4.10 and system DejaVu fonts on Linux. It does not automatically update with new results.

OpenAI Codex adapted the earlier pilot code, executed the study and drafted the analysis and report.

### Files on this branch

The scripts regenerate the full candidate tables locally. Run the experiment before running the results checks. Large generated CSVs are omitted from Git.
