# Tensor price supplement · revision 4

Run from this directory with Python 3.12.16 and the versions in v1/requirements.txt. The original archive contents remain in v1. Reproduction overwrites result files in this working copy. Use a separate extraction for comparisons. PDF compilation uses a standard TeX Live installation with Latin Modern, amssymb, booktabs, fancyhdr, geometry, graphicx, hyperref and xcolor.

## Quick checks using supplied outputs

    python -m pip install -r v1/requirements.txt
    python test_local.py
    python verify.py
    python bounds.py
    python extension.py
    python peel.py
    cd .. && make figures && cd research
    cd .. && make paper

## Full CPU rerun

    bash run.sh

The eight main jobs run concurrently. To run sequentially remove both the background ampersand and the pids+= line from run.sh. Floating point trajectories and bases chosen at repeated singular values can depend on BLAS, platform and library versions. The byte comparison in verify.py targets the archived environment. A byte mismatch elsewhere merits numerical inspection. No network or GPU is required after installation.

## Files and conventions

- v1 holds the original scripts, README and results. repro contains the fresh original-run tables. The expansion reuses v1/train.py for matchings, angles and chain Adam.
- experiment.py generates products, scores, cut spectra, certificates, direct decompositions and matched ALS and Adam runs. Files named family_rank_tree.csv contain five rows per specification. Family triple means two triples and one pair. Tree 0 denotes a chain and 1 a balanced tree. Read edges, profile and tails as space-separated strings. Cut order is prefixes of lengths 1 to 7 or blocks 01, 23, 45, 67 and 0123. The field id is scoped to family. Shared initializations use seeds 0 through 4. Each random core of shape a by b by c has entry standard deviation 1/sqrt(bc), with the first two dimensions flattened. Rotations use v1 seed 147. The triple angles are the two stored angles and their sum. Mixed multipartite assignments use seed 332.
- In each raw row svd is a repeated deterministic direct loss. loss0 through loss400 refer to Adam. als1, als5 and als10 count sweeps. lower is the largest discarded mass. drop is the group projection upper bound. volume and entropy sum crossing counts and entropy over actual architecture cuts. Weighted coordinate scores begin with w.
- verify.py recomputes bounds with exact rational strengths. cases.csv combines five starts and adds exact (1 if the bounds coincide), lo and hi as rational strings and best as the lowest feasible loss found including projection. The averaged seed field has no analytical use. examples.csv checks the two propositions numerically. test_local.py independently constructs all 30 local least-squares design matrices at a test initialization. bounds.py tests geometry bounds and counts strict topology differences. results.txt records these checks.
- placement.py creates orders.txt, placement.csv and selection.csv. Order entries give the logical variable at each physical slot. Score ties within 1e-10 receive equal weight. random is the uniform average. svd is the best direct fit in that pool. A policy mean is the unweighted mean of error within group and tree. The grid is row-major 2 by 4. The extra tall grid in examples.csv and Figure 1 is 4 by 2.
- figures.py generates both included vector figures. ../paper/paper.tex is the editable paper. ../FINDINGS.md summarizes the conclusions.

The original and revised studies share data and code. This is a reproducibility check within the same workflow, not an independent replication.

## Revision 4 additions

Run `python peel.py >peel.txt` after extension.py. It uses exact fractions for all rank-two certificates. peel.csv joins on group, tree and id at rank two. hi is the whole-group error, product repeats the product-bound result, peel records whether Theorem 2 applies, and cuts lists the sites on one side of each cut that the certificate keeps. An empty cuts field with peel true means that no cut is needed. certified is true if either test succeeds. The script also checks the rank-four example of Section 4.1. The Lean proof is in ../lean.

## Revision 3 additions

Run `python extension.py >extension.txt` from this directory after generating cases.csv. The single-cut fields and historical summaries remain unchanged. The new extension.csv joins on group, tree, r and id. lo and hi are the original rational bounds. product_lo maximizes the independent-block lower bound over both orientations of each cut. The space-separated sides list the sites of one maximizing collection. Read this column as text to preserve leading zeros. An empty collection witnesses zero. improved compares product_lo to lo and certified compares it to hi using fractions.

The dense column uses dense.py to construct targets separately and project full unfoldings in the original basis. difference is the absolute gap between dense and archived direct losses. The archived run used NumPy 2.3.5 with OpenBLAS 0.3.30. An implementation may choose a different subspace at a tied cutoff. Verification compares the exact fields and checks feasibility and the tail bounds for fresh dense fits. It also tests two optimal local choices on pair ID 4. In extension.txt the condition True denotes all fair strengths and False covers mixed and reversed assignments.
