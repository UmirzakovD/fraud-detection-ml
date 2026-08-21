# IEEE-CIS Fraud Detection

[![CI](https://github.com/UmirzakovD/fraud-detection-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/UmirzakovD/fraud-detection-ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end fraud detection pipeline: EDA → feature engineering → 4 models (Logistic
Regression, XGBoost, LightGBM, CatBoost) → Optuna hyperparameter tuning → threshold
optimization → production considerations (inference latency). Built leakage-free
with a time-based split, fully run end-to-end, and results documented throughout.

**Best model: LightGBM — Test ROC-AUC 0.8991 (0.9047 on the full 590k dataset) · PR-AUC 0.5308**

| | |
|---|---|
| ![Target distribution](images/target_distribution.png) | ![Precision-Recall curve](images/precision_recall_curve.png) |
| ![LightGBM feature importance](images/feature_importance_lgbm.png) | ![Correlation matrix](images/correlation.png) |

Fully executed notebooks (with charts/tables/conclusions) — [`notebooks/`](notebooks/):
[01 EDA](notebooks/01_eda.ipynb) · [02 Preprocessing](notebooks/02_preprocessing.ipynb) ·
[03 Models](notebooks/03_models.ipynb) · [04 Tuning](notebooks/04_tuning.ipynb)

---

## Project Description

A machine learning project that classifies credit card transactions as **fraud** or
**legitimate**, based on Kaggle's IEEE-CIS Fraud Detection competition. The project
covers the full pipeline: EDA, feature engineering, training several gradient boosting
models, and hyperparameter tuning.

## Dataset

- Source: Kaggle `ieee-fraud-detection` (`train_transaction.csv` + `train_identity.csv`)
- ~590,540 transactions x 434 columns (after the join)
- Target: `isFraud` (0 = legitimate, 1 = fraud), **~3.5% fraud** — strongly imbalanced
- Worked with a 200,000-row random sample to save time
  (the full dataset can be switched to at any time via the `USE_FULL_DATA = False` constant)

## Problem Statement

Build a model for a bank/payment system that scores every transaction in real time as
"fraud risk" or not. The main challenge is the strong class imbalance (3.5% fraud) and
the asymmetric cost of misprediction (a missed fraud is a direct financial loss; a
wrongly blocked legitimate transaction is customer friction).

## EDA Summary

- 7,099 frauds (**3.55%**) in the 200,000-row sample — `train_identity` only has
  records for 24.4% of the 590,540 total transactions → the join was done as a
  **LEFT JOIN** on `train_transaction` (missing identity is itself a meaningful
  signal: fraud rate is 2.09% for transactions with no `DeviceType`, vs. 10.58% for
  "mobile").
- Of 432 feature columns, 110 are in group A (<5% missing), 108 in group B
  (5-50%), and **214 (49.5%) in group C** (>50% missing) — a differentiated
  strategy was applied per group.
- `TransactionAmt` is strongly right-skewed: mean=135.19 is 1.96x the median
  (68.95), 99th percentile=1104 but max=31,937 — a log-transform makes the
  distribution more balanced.
- Fraud rate by `ProductCD` ranges from 2.03% (`W`) to 12.08% (`C`) (~6x
  difference); fraud rate also varies sharply by `card1` — these columns carry
  strong signal (not dropped).
- Raw columns have weak linear correlation with the target (strongest is `V44`
  at +0.259) → the fraud signal lives in non-linear interactions, which is why
  boosting models are used.

Full analysis: [`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)

## Preprocessing

- **Time-based split** (by `TransactionDT`): train (first 70%) / validation
  (next 15%) / test (last 15%). A random split was NOT used, because fraud
  patterns drift over time — a random split would look better than a real
  production setting and give a falsely optimistic result.
- **Feature selection**: of 439 columns, **179 were dropped** (id_like: 1,
  constant: 1, almost_constant: 23, high_missing: 3, **duplicate: 151** — the
  largest category, 84% of all drops), leaving **260 columns**. `card1`,
  `addr1`, and `DeviceInfo` were deliberately KEPT based on the EDA findings.
- **Categorical encoding**: label + frequency encoding, fit ONLY on the train
  split and applied to val/test (to avoid leakage).

Full code: [`notebooks/02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb),
[`src/preprocessing.py`](src/preprocessing.py)

## Feature Engineering

- `TransactionAmt_log` — log1p transform
- `hour`, `dayofweek` — periodic signal derived from `TransactionDT`
- `card1_freq` — frequency encoding for `card1`
- `nan_count` — number of missing columns per row (an identity-missing fraud signal)

## Models

| Model | Library | Key parameters |
|---|---|---|
| Logistic Regression | scikit-learn | `class_weight='balanced'`, standardized features |
| XGBoost | xgboost | `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, GPU→CPU auto-fallback |
| LightGBM | lightgbm | `num_leaves`, `max_depth`, `min_child_samples`, GPU→CPU auto-fallback |
| CatBoost | catboost | native categorical features, `depth`, `l2_leaf_reg`, GPU→CPU auto-fallback |

All boosting models were trained with `early_stopping_rounds=100` (not a fixed
`n_estimators`). In environments without a GPU (this project was developed on an
Apple Silicon laptop, no CUDA GPU), the code automatically falls back to CPU mode.

Full code and results: [`notebooks/03_models.ipynb`](notebooks/03_models.ipynb)

## Hyperparameter Tuning

Given the time budget, only **LightGBM** was tuned via Optuna
(`n_trials=10`, `timeout=600`s, TPE sampler, 10 trials finished in ~169s).
GridSearchCV/RandomizedSearchCV were NOT used (too slow). The parameter logic
found for LightGBM (similar `learning_rate`, equivalent depth via
`2^max_depth ≈ num_leaves`, regularization ratio) was manually adapted for
XGBoost and CatBoost.

| Model | Before tuning (val ROC-AUC) | After tuning (val ROC-AUC) | Delta | Final decision |
|---|---|---|---|---|
| LightGBM (tuned via Optuna) | 0.9091 | 0.9115 | +0.0025 | tuned version adopted |
| XGBoost (manually adapted) | 0.9059 | 0.9127 | +0.0068 | tuned version adopted |
| CatBoost (manually adapted) | 0.8919 | 0.8891 | **−0.0028** | **defaults kept** |

**Observation:** the direction found for LightGBM (lower `learning_rate` ≈
0.012, larger trees, stronger subsample/colsample regularization) also
generalized well to XGBoost (Delta +0.0068). For CatBoost, the opposite
happened — the adapted parameters performed worse than CatBoost's own
defaults (reason: CatBoost's single `l2_leaf_reg` was substituted with the
average of LightGBM's two separate `reg_alpha`/`reg_lambda` values, and this
approximate adaptation didn't fit well with CatBoost's ordered-boosting
heuristic). **CatBoost was therefore left untuned, and the default parameters
from notebook 03 were adopted as final** — a deliberate decision: optimal
parameters found for one library don't always transfer directly to another.

Full code: [`notebooks/04_tuning.ipynb`](notebooks/04_tuning.ipynb)

## Results

Final evaluation on the **test set** (never seen during model development,
used only once for this final evaluation) — on the 200k-row sample,
time-based split (train 140k / val 30k / test 30k):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.8253 | 0.1703 | 0.1271 | 0.6928 | 0.2148 |
| XGBoost | 0.8964 | 0.5243 | 0.7965 | 0.3355 | 0.4721 |
| **LightGBM** | **0.8991** | **0.5308** | 0.8136 | 0.3382 | 0.4778 |
| CatBoost | 0.8862 | 0.5179 | 0.8009 | 0.3263 | 0.4637 |

**Best model: LightGBM** (test ROC-AUC 0.8991, PR-AUC 0.5308) — ahead of
XGBoost (0.8964) by +0.0027, and **ahead of CatBoost (0.8862, the lowest of
the three boosting models) by +0.0129** on ROC-AUC. CatBoost's lower result
is explained by the fact that, in notebook 02, categorical columns were
already converted to numbers via label+frequency encoding — this removes
most of the benefit of CatBoost's main advantage (its own built-in
target-statistics encoding over raw string categories). All three boosting
models clearly outperformed the Logistic Regression baseline (0.8253/0.1703)
— on PR-AUC, LightGBM is almost 3.1x better, confirming that the fraud
signal lives in non-linear interactions between features. Model selection
was based on ROC-AUC/PR-AUC/Recall rather than accuracy — because with 3.5%
fraud, a trivial model that predicts "everything is legitimate" would still
score ~96.5% accuracy, while having Recall=0.

**Overfitting (train vs. validation ROC-AUC):**

| Model | Train ROC-AUC | Val ROC-AUC | Gap |
|---|---|---|---|
| Logistic Regression | 0.8727 | 0.8469 | 0.0258 |
| XGBoost | 0.9899 | 0.9059 | 0.0840 |
| LightGBM | 0.9937 | 0.9091 | 0.0847 |
| CatBoost | 0.9569 | 0.8919 | 0.0650 |

`early_stopping_rounds=100` kept the gap under control (e.g. XGBoost stopped
at `best_iteration=720`, LightGBM at `best_iteration=317` — both well short
of the 3000 upper bound). Four approaches to further reduce the gap are
discussed in detail in `03_models.ipynb`: stronger regularization, fewer
features, more training data, and more aggressive early stopping combined
with time-based CV.

### Threshold optimization

All Precision/Recall numbers above are computed at the default
`threshold=0.5`. Searching for the F1-optimal threshold on the validation
set gave **0.193** (not 0.5) — showing that the default threshold does not
maximize F1:

| Metric | @0.50 | @0.193 | Delta |
|---|---|---|---|
| Precision | 0.8136 | 0.5580 | −0.2556 |
| Recall | 0.3382 | 0.4649 | **+0.1267** |
| F1 | 0.4778 | 0.5072 | +0.0294 |

Confusion matrix (test, 30,000 rows): @0.50 → TN=28,818 FP=85 FN=726 TP=371;
@0.193 → TN=28,499 FP=404 FN=587 TP=510. In other words, lowering the
threshold catches 139 additional fraudulent transactions (TP 371→510, FN
726→587), at the cost of 319 additional legitimate transactions being
flagged (FP 85→404). Since the cost of a False Negative is usually higher
than a False Positive for a bank, this trade-off is worthwhile — the
threshold was chosen using only the validation set, with the test set used
solely for final evaluation (no leakage). ![Precision-Recall curve](images/precision_recall_curve.png)

### LightGBM retrained on the full dataset (590,540 rows)

The best model — LightGBM — was also retrained on the full dataset
(`USE_FULL_DATA=True`, train 413k / val 88k / test 88k):

| Version | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| LightGBM (200k sample) | 0.8991 | 0.5308 | 0.8136 | 0.3382 | 0.4778 |
| **LightGBM (590k, full dataset)** | **0.9047** | **0.5419** | 0.7916 | 0.3500 | 0.4854 |

Every metric improved on the full dataset (ROC-AUC +0.0056, PR-AUC +0.0111)
— more examples let the model learn rare fraud patterns better.

### Inference latency (production argument)

`predict_proba` time was measured on the 30,000-row test set:

| Model | Total (ms) | Per 1k rows (ms) |
|---|---|---|
| Logistic Regression | 2.2 | 0.073 |
| **XGBoost (fastest boosting model)** | 51.6 | 1.721 |
| CatBoost | 65.5 | 2.185 |
| LightGBM | 106.3 | 3.543 |

A counter-intuitive result: LightGBM has the fewest trees (317, vs. 720 for
XGBoost and 1709 for CatBoost), yet was actually the **slowest** at
inference — latency here depends on the library's internal predict
implementation rather than tree count. In practice the difference (~50-100ms
/ 30k rows) is negligible for real-time scoring, so LightGBM remains the
best choice overall thanks to its ROC-AUC/PR-AUC advantage.

## Feature Importance

Top-20 feature importance for each boosting model:
- ![XGBoost](images/feature_importance_xgb.png)
- ![LightGBM](images/feature_importance_lgbm.png)
- ![CatBoost](images/feature_importance_catboost.png)

Of 48 union features, only **`C1`** appears in all three models' Top-20 (low
overlap: the models emphasize different columns due to different
split mechanisms), and 10 more features appear in two of the three models'
Top-20 (details: `03_models.ipynb`, sections 18-19).

## Business Decision

If 100 out of 1000 transactions are flagged as "fraud" and 30 of them are
actually fraud: **Precision = 30%**, with 70 False Positives (customer
friction, operational cost). For a bank, a **False Negative (a missed
fraud) usually costs more than a False Positive** — direct financial loss
and compliance risk. This is why threshold selection often favors Recall,
even at the cost of lower Precision.

**A concrete answer from our own model (see the Threshold optimization
section above):** YES, the threshold should be changed — the default 0.50
is not F1-optimal. Lowering the threshold to 0.193 increases Recall on the
test set by +12.7 percentage points (0.3382→0.4649, i.e. 139 additional
frauds caught), while Precision drops by 25.6 percentage points
(0.8136→0.5580, 319 additional False Positives). Since the cost of a False
Negative is higher than a False Positive, this trade-off is worthwhile in
practice; the final threshold could be tuned further based on the actual
FP/FN cost ratio. Full analysis: `03_models.ipynb`, Threshold optimization
and section 23.

## Repository Structure

```
fraud-detection-ml/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_models.ipynb
│   └── 04_tuning.ipynb
├── src/
│   └── preprocessing.py
├── tests/
│   └── test_preprocessing.py
└── images/
    ├── target_distribution.png
    ├── correlation.png
    ├── feature_importance_xgb.png
    ├── feature_importance_lgbm.png
    ├── feature_importance_catboost.png
    └── precision_recall_curve.png
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Once Kaggle credentials are configured (`~/.kaggle/kaggle.json` or the
`KAGGLE_API_TOKEN` env var), place `train_transaction.csv` and
`train_identity.csv` in the `data/` folder and run the notebooks in order
(`01` → `02` → `03` → `04`).

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

Unit tests cover the pure preprocessing functions in
[`src/preprocessing.py`](src/preprocessing.py) — memory downcasting,
the time-based split, feature engineering, column-drop selection, and
categorical/frequency encoders (including the leak-free "fit on train
only" behavior).
