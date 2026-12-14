# First results on the real ledger (Nov 8, 2026, single seed, not yet final)

> **Superseded.** These are the first single seed results from November 8, kept as a progress record. The final numbers (5 seeds, slightly revised feature vocabulary) are in `report/report.pdf` and `experiments/results/summary_*.csv`.

Data check: 256,232 lines, 102,429 entries, 850 anomalous entries, marking counts identical to the data paper.

## Whole ledger, review budget of 100 and 1,000 entries

| Method | P@100 | P@1000 | FSR@1000 | Types reached in top 1,000 (of 8) |
|---|---|---|---|---|
| Rules, ties by amount (baseline) | 0.47 | **0.245** | **0.263** | 7 |
| Rules, ties in file order | 0.49 | 0.110 | 0.114 | 7 |
| kNN reference | 0.12 | 0.157 | 0.182 | 5 |
| Embedding autoencoder, seed 0 | 0.15 | 0.111 | 0.178 | 4 |
| Benchmark paper, kNN | 0.17 | 0.215 | 0.301 | 6 |
| Benchmark paper, AE-emb (3 seed mean / seed 0) | 0.40 / 0.19 | n/a / 0.133 | n/a | n/a |

Reading: on the claim as drafted, the rules win. Six of eight anomaly types were injected into the rule populations, so the rules start ahead.

## What the autoencoder finds that the rules miss

Recall within the top 1,000 entries, per marking:

| Marking | Rules (amount) | Autoencoder | kNN |
|---|---|---|---|
| M1 high amount | 0.98 | 0.38 | 0.06 |
| M2 high cash | 0.70 | 0.00 | 0.08 |
| M3 delayed | 0.02 | 0.00 | 0.02 |
| M4 very delayed | 0.02 | 0.02 | 0.67 |
| M5 non working hours | 0.06 | 0.04 | 0.63 |
| M6 weekend | 0.29 | 0.00 | 0.00 |
| M7 shadow bank account | 0.03 | **0.98** | 0.00 |
| M8 cross linked clearing | 0.00 | 0.00 | 0.00 |

## Reranking inside each rule population (P@100)

| Population | Size | Random order | Rules | Autoencoder | kNN |
|---|---|---|---|---|---|
| High amount | 2,000 | 0.098 | 0.47 | **0.61** | 0.39 |
| High cash | 402 | 0.473 | 0.64 | 0.81 | **0.87** |
| Delayed | 8,207 | 0.038 | **0.26** | 0.08 | 0.12 |
| Weekend or after hours | 16,493 | 0.025 | **0.41** | 0.05 | 0.14 |

## Replication gaps to investigate (component C)
* Autoencoder P@100 0.15 vs paper 0.19 to 0.64 across seeds; P@1000 0.111 vs paper seed 0 0.133.
* kNN P@1000 0.157 vs paper 0.215. Likely cause: feature encoding differences (paper's exact mapping in its Supplementary Table S3).

## Claim options this suggests
1. Original claim (autoencoder beats rules at 1,000): currently fails. A valid, reportable "no".
2. Complement claim: a review list that adds the autoencoder's top entries to the rule list reaches more anomaly types (FSR, type coverage) than rules alone at the same budget.
3. Rerank claim: inside the high amount and high cash populations, the autoencoder orders flagged entries better than the rules.
All single seed so far; 5 seeds on Wulver before committing.
