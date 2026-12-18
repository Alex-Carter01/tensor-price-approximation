# Which compressed classifier keeps its predictions?

Alexander Carter · Independent Researcher · 18 December 2026 · Exploratory pilot

[Open the PDF](Task-Aware-Tensor-Geometry.pdf)

At the same storage budget, some ways of compressing a digit classifier preserve its decisions better than others. We asked whether matching the trained model’s behavior selects a better ordering than measuring the entropy of typical digit images.

## One trained model, 720 ways to compress it

A dense classifier reads 64 pixels and produces ten class scores. Each pixel address has six binary digits. Changing the order of those bits changes what the tensor train must carry across each cut. We compressed the same learned weights under every permutation and restored pixel order before scoring. No candidate was retrained.

A rank cap limits the number of intermediate channels. Cap 4 stored 198 coefficients including intercepts, 69.5% fewer than the dense model’s 650. Cap 6 stored 354, a 45.5% reduction. The dense classifier averaged 96.42% accuracy and 0.17038 nats of test loss.

## What each choice cost on unseen images

| Selection rule | Δ loss, 4 | Accuracy, 4 | Δ loss, 6 | Accuracy, 6 |
| --- | ---: | ---: | ---: | ---: |
| Random order | 0.88023 | 66.55% | 0.30366 | 88.99% |
| Class-mean entropy | 0.79034 | 68.22% | 0.22590 | 90.75% |
| Weight error | 0.80459 | 67.94% | 0.19075 | 92.22% |
| Activation change | 0.71666 | 72.53% | 0.19255 | 92.06% |
| Fisher score | 0.74596 | 71.92% | 0.19256 | 92.36% |
| Validation loss | 0.70192 | 74.00% | 0.19197 | 92.08% |

Δ loss is the increase in average test cross-entropy over the dense classifier, in nats per image. Smaller is better. Accuracy counts correct labels. Cross-entropy also penalizes confident mistakes. The random row averages all candidates exactly.

## The strongest practical comparison

At cap 4, matching activations preserved 4.31 more percentage points of accuracy than entropy with the same 198 coefficients. At cap 6, Fisher gained 1.61 points over entropy. Weight error gave the lowest mean loss there. No method matched the dense model.

## How the selectors see a mistake

## A prediction can survive a large parameter change

Imagine two compressed models. One changes weights on pixels that are usually blank. The other alters the stroke that separates a 3 from an 8. Weight error can score them equally. Activation change measures how much those edits move the ten class scores on actual training images, after removing shifts common to all ten scores.

Fisher goes one step further. For one image, let p be the dense model’s class probabilities and d the ten score changes. The score is half the variance of d under p, averaged over images. A change that disrupts two plausible labels receives more weight than the same change between two unlikely labels.

Class-mean entropy measures the complexity of average images for each label. It never asks what a specific compressed model would predict. Validation loss checks candidate predictions against actual held-out labels before the final test.

## What the experiment established

Across ten stratified splits, Fisher lowered mean loss versus class-mean entropy by 0.04438 nats at cap 4 and 0.03334 at cap 6. It won 8 of 10 and 10 of 10 comparisons. Activation change beat Fisher on average at cap 4 and was effectively tied at cap 6. They chose the same order on six of ten cap-6 splits.

Fisher estimates how much predicted probabilities change for small perturbations. At one-thousandth of the actual perturbation, median relative error against exact predictive KL was about 0.1% or less. At full compression it was 70.7% and 55.6%. Prediction drift also differs from loss against true labels. A useful ranking can coexist with poor numerical estimates.

## What to use and when

When labels are scarce but representative inputs and a dense model are available, start with activation change. With labeled validation data, compare directly against validation loss. Both require forming candidates here. Class-mean entropy uses labeled prototypes but can factor just its winner.

We used scikit-learn digits, seeds 147–156, and 1,077 training, 360 validation and 360 test images per split. We fit L2 logistic regression, centered the class scores and used direct TT-SVD. Selections preceded test scoring. The 14,400 rows share images. This differs from the earlier 60-order study of separately trained models. Dense reconstruction for evaluation establishes no inference speedup.

## Sources and disclosure

- [Novikov et al. • Tensorizing Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2015/hash/6855456e2fe46a9d49d3d3af4f57443d-Abstract.html)
- [Hsu et al. • Fisher-weighted low-rank approximation](https://arxiv.org/abs/2207.00112)

OpenAI ChatGPT agents designed and ran this exploratory pilot and drafted the report. The results have not undergone independent replication.

