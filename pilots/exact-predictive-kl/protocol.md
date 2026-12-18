# Decision record • 18 December 2026

Written before examining new KL selections or cap 8. Prior results for the other selectors at 4 and 6 and large Fisher approximation errors are known. This is a retrospective extension on the same examples. 

Hypothesis — minimizing exact forward train predictive KL instead of Fisher reduces mean test cross-entropy at cap 4. Primary endpoint is mean paired KL-selected minus Fisher-selected test CE across seeds 147–156. Zero or positive falsifies the directional prediction. The severe-compression advantage predicts a more negative contrast at 4 than at 6 and 8 separately. Descriptive comparisons only.

Recompute all 720 input orders on the original stratified 1077/360/360 train/validation/test partitions using the original fit, preprocessing, TT-SVD and lexicographic 1e−10 tolerance. Add cap 8 and exact KL. Freeze decisions before computing test losses. Compare activation, Fisher, class-mean entropy and labeled validation CE. Check archive agreement, stable log probabilities, small perturbations at 0.001, disagreement, within-split rank correlations, magnitude errors and elapsed stage times. No additional data or inferential tests.
