# Version history

## Revision 4 · 28 December 2026 · not yet tagged

- Added §4. Theorem 1 gives the optimal rank-two error on every chain. Theorem 2 gives a certificate for trees. A rank-four example shows where whole-group projection stops being optimal. Later sections are renumbered.
- Added a Lean 4 proof of Theorem 1 for real tensors in `lean/`.
- Added `research/peel.py` with exact certificates. Certified optima rise from 3,183 to 3,413 of 3,500. The original tables and fitting data are unchanged.
- Updated the AI disclosure. Author review of the new material, apart from the formally checked statement, is pending.

## v1.1.0 · Revision 3 · 17 December 2026

- Added the product lower bound in §6.2 and exact witnesses for all 3,500 cases. An additional 85 optima are certified. Tables 1 and 2 preserve the original comparison.
- Added a reproducible tie example and full-space SVD sensitivity checks in §6.3. Documented how family weighting affects optimizer comparisons.
- Cited [Thomas Barthel (2025), Eq. (1)](https://arxiv.org/abs/2512.20215) for the tree spectral bounds. Clarified mutual information normalization, rank assumptions, placement direction and sampling. Corrected the tree cube correlation to 0.386.
- Integrated the new checks into verification and reproduction. No changes to the original fitting data.

## v1.0.0 · Revision 2 · 17 December 2026

Initial public preprint, experiments and single-cut certificates.
