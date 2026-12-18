# Uniform ranks won on a synthetic language task

Alexander Carter · Independent Researcher · 18 December 2026 · Exploratory pilot

[Open the PDF](Transformer-Rank-Allocation.pdf)

Can a small transformer retain more of its predictive performance by assigning different ranks to different matrices? At both storage budgets tested, equal ranks gave the lowest mean loss among the three compression policies.

## Held-out loss at matched storage

Each bar shows the average increase in next-token negative log likelihood (NLL) over the dense reference. Lower is better. The budgets count all stored model coefficients, including 2,088 that stayed dense.

| Policy | 4,776 coefficients | 7,464 coefficients |
| --- | ---: | ---: |
| Equal ranks | 1.932 | 0.903 |
| Weight tails | 2.388 | 1.390 |
| Activation energy | 2.376 | 1.405 |

## Results across five trained models

| Allocation | Stored coefficients | NLL, nats/token | Perplexity |
| --- | ---: | ---: | ---: |
| Dense baseline | 11,304 | 0.764 | 2.15 |
| Uniform rank 4 | 4,776 | 2.696 | 16.59 |
| Weight tails | 4,776 | 3.152 | 29.79 |
| Activation energy | 4,776 | 3.140 | 27.07 |
| Uniform rank 8 | 7,464 | 1.667 | 5.53 |
| Weight tails | 7,464 | 2.154 | 9.28 |
| Activation energy | 7,464 | 2.168 | 9.81 |

Perplexity is the average of the exponentiated losses across seeds. Activation allocation raised NLL relative to uniform by 0.444 and 0.501 nats per token on average. It beat uniform on one of five seeds at the smaller budget and none at the larger budget.

## Scope of the negative result

All three compression methods degraded the dense baseline. This CPU experiment used locally trained synthetic transformers. It does not establish how rank allocation behaves in pretrained large language models.

## What went into the allocation decision

## Keep the factors fixed, vary the ranks

Each two-block causal transformer used one attention head, width 24 and feedforward width 48. We compressed query, key, value, attention output and both feedforward projections per block. Token and position embeddings and the language head stayed dense.

Every policy used the same ordinary singular-vector basis. Storing a rank r approximation to an m by n matrix costs r(m + n) scalars. A matrix stayed dense when factors would cost as much or more. Uniform ranks 4 and 8 set the eligible budgets of 2,688 and 5,376 scalars. Dynamic programming allocated exactly those totals for each alternative.

## Two local objectives, one system-wide test

The weight policy minimized total discarded squared singular values. The activation policy minimized local squared output changes on 128 separate calibration sequences, using the original dense inputs to each matrix. Neither method refit the weights after truncation.

Preserving one projection’s output does not guarantee that the next layer will see the same inputs after other projections change. Such interactions are a possible explanation for the result. The pilot did not isolate their effects. Activation minus weight-tail NLL was −0.012 and +0.015 across the budgets, so the direction changed.

## How to interpret five seeds

Seeds 11–15 varied both initialization and data. Per seed, 4,096 training, 128 calibration and 512 test sequences were disjoint. A shared template generated 16-token sentences with seven random choices and a repeated object. Training used 500 Adam steps. Each evaluation covered 7,680 next-token targets. Only five trained models contribute paired comparisons.

Next, test a pinned pretrained checkpoint on real text with disjoint calibration and evaluation articles. Keep the same storage accounting and factor basis. Compare one-matrix changes with joint changes to test whether downstream interactions explain the gap. Stored scalar counts alone establish no speed or memory benefit at runtime.

## Sources and disclosure

- [ASVD • Activation-aware singular value decomposition](https://arxiv.org/abs/2312.05821)
- [SVD-LLM V2 • Matrix-specific compression ratios](https://arxiv.org/abs/2503.12340)

OpenAI ChatGPT agents designed and ran this exploratory pilot and drafted the report. The results have not undergone independent replication.

