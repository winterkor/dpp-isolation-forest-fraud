# DPP Sampling for Isolation Forest — Fraud Detection

UROP project, Spring 2026, SUTD. Supervisor: Prof. Daniel Leykam.

## Overview

Isolation Forest builds each tree on a random subset of rows and features. This
project asks whether replacing that random selection with a **Determinantal Point
Process (DPP)** — which samples subsets that are diverse by construction — improves
fraud detection on a tabular dataset.

We benchmark six configurations: a full-data baseline, random row and random feature
sampling, DPP feature sampling, and two DPP–Isolation Forest variants (single-stage and
a two-stage design adapted from Thakkar et al., 2024). The main result is twofold. DPP
sampling outperforms random sampling at an equal sampling budget, and the two-stage
design outperforms the single-stage one — both consistent with the diversity hypothesis.
However, no subsampling method outperforms the full-data baseline. We attribute this to a
structural property of the dataset: fraud is almost entirely explained by a single
feature, so any method that discards rows or features loses part of the dominant signal,
leaving little for diversity to exploit.

## Dataset

Synthetic Financial Fraud Dataset (Kaggle):
https://www.kaggle.com/datasets/umitka/synthetic-financial-fraud-dataset/data

- 10,000 transactions, 5% fraud (500 fraudulent, 9,500 normal).
- 10 raw features; 19 after one-hot encoding the categorical columns
  (`transaction_type`, `merchant_category`, `country`).
- Fraud is dominated by `amount` (fraud mean ≈ $1,657 vs. normal ≈ $100). The next
  most informative features are `device_risk_score` and `ip_risk_score`; the remaining
  categorical features carry little class signal.

In PCA space the two classes separate almost entirely along the first component, which
is driven by `amount`. This near-total separation along one axis is central to
interpreting the results below.

## Methods

All experiments use `contamination='auto'` (decision threshold −0.5), features
standardized to zero mean and unit variance before any DPP kernel is built, and random
seed 42. Scaling matters: on unscaled data the DPP kernel is dominated by the variance of
`amount` and the sampler collapses onto that single feature, eliminating the diversity it
is meant to introduce.

| Approach | Description | Notebook |
|---|---|---|
| Baseline | Isolation Forest on all 19 features and all rows | `sampling_benchmark.ipynb` |
| 1. Random Row Sampling | Each tree trained on 256 randomly chosen rows | `sampling_benchmark.ipynb` |
| 2. Random Feature Sampling | Each tree trained on a random feature subset | `sampling_benchmark.ipynb` |
| 3. DPP Feature Sampling | Feature subset chosen by a DPP on the feature kernel | `sampling_benchmark.ipynb` |
| 4. DPP-IF Single Stage | Combined row + feature DPP in one pass | `dpp_if_experiments.ipynb` |
| 5. DPP-IF Two Stage | Aggregate diverse rows globally, then feature DPP (Thakkar et al., 2024) | `dpp_if_experiments.ipynb` |

`sampling_benchmark.ipynb` is the main benchmark and also produces the PCA
visualizations. `dpp_if_experiments.ipynb` implements the two DPP-IF variants. Two
earlier notebooks — `isolation_forest_fraud_detection.ipynb` and
`First_Isolation_Forest.ipynb` — contain initial exploration under the deprecated
`contamination=0.05` setting and are retained for history only; their figures are not
valid comparisons and are marked as such.

### Reproducing

```bash
pip install -r requirements.txt
# obtain Financial_Fraud_Dataset.csv from the Kaggle link above
jupyter notebook sampling_benchmark.ipynb
```

Run `sampling_benchmark.ipynb` first — it writes `benchmark_results.json`, which
`dpp_if_experiments.ipynb` reads when comparing the DPP-IF variants against the other
approaches.

## Results

All values under `contamination='auto'`, threshold −0.5. Raw numbers in
`benchmark_results.json`.

| Method | Fraud F1 | Normal F1 |
|---|---|---|
| Baseline IF (all features, all rows) | **0.26** | 0.82 |
| 1. Random Row Sampling | 0.15 | 0.60 |
| 2. Random Feature Sampling | 0.16 | 0.64 |
| 3. DPP Feature Sampling | 0.19 | 0.72 |
| 4. DPP-IF Single Stage | 0.18 | 0.69 |
| 5. DPP-IF Two Stage | 0.20 | 0.74 |

- **DPP outperforms random at an equal budget:** Approach 3 (0.19) > Approach 2 (0.16),
  and Approach 5 (0.20) > Approach 4 (0.18).
- **Two-stage outperforms single-stage:** Approach 5 aggregates ≈7,892 unique diverse
  rows across 60 × 256 DPP draws (≈79% of the dataset) before a feature DPP, gaining 0.02
  F1 over the single-pass design.
- **The diversity difference is measurable:** DPP-selected subsets have a higher average
  pairwise distance than random subsets (6.03 vs. 5.91, averaged over 100 runs).
- **No subsampling method beats the baseline (0.26).**
- **Recall is 1.00 for every method** — all fraud is caught; the methods differ only in
  precision (false-alarm rate).

### Figures

![All transactions in PCA space, colored by class](assets/pca_all_points.png)

*All 10,000 transactions projected onto the first two principal components. Fraud and
normal are almost fully separated along PC1, which is driven by `amount`.*

![Rows selected by random vs. DPP sampling](assets/pca_sampling_comparison.png)

*Rows selected by random sampling vs. DPP sampling, shown in PCA space. The DPP draw
spreads its selections more widely across the space.*

![Average pairwise distance: random vs. DPP](assets/pairwise_distance_comparison.png)

*Distribution of average pairwise distance within selected subsets over 100 runs. The
DPP distribution is shifted right (mean 6.03 vs. 5.91), quantifying the diversity
difference. The distributions overlap, so the gap is consistent but modest.*

## Discussion

The two directional results (DPP > random, two-stage > single-stage) support the
hypothesis that enforced diversity helps an Isolation Forest ensemble. The absence of any
improvement over the baseline appears to be a property of this dataset rather than of the
methods. We propose the following explanation: because fraud here is concentrated almost
entirely in `amount`, with near-complete class separation along a single PCA axis, the
full-data baseline retains that dominant signal in full, while every subsampling method
discards some of it. DPP-enforced diversity is most useful when anomalies have varied
feature signatures; when one feature explains nearly all the fraud, there is little
diversity for it to exploit.

This suggests the dataset is a poor showcase for DPP rather than evidence against it. A
natural next step is to evaluate on data with more heterogeneous anomalies — for example,
a synthetic construction in which different fraudulent transactions are anomalous in
different features — where diversity-aware sampling would be expected to matter more.

## References

- Thakkar et al. (2024). DPP-based Isolation Forest. *(basis for the two-stage approach)*
