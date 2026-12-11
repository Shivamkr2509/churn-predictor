# `churn-olist` — Customer Churn Prediction on Olist Brazilian E-Commerce

End-to-end, leakage-free customer churn prediction pipeline on the public Olist Brazilian E-Commerce dataset (`olistbr/brazilian-ecommerce`), framed around **top-decile retention campaign targeting**.

## Business Framing & Key Data Findings
- **Severe class imbalance & window distinction:** Across the raw `93,358` customers with a delivered order (`96,096` unique customers overall), **3.00%** (`2,801 / 93,358`) ever place a second delivered order across all dates—and `29.55%` (`922 / 3,120`) of delivered repeat gaps happen within `<= 1` day (split checkouts inside our 7-day observation window). Once those immediate split-cart orders are absorbed before `t_obs` and evaluation is fixed to `(t_obs, t_obs + 180 days]`, only **~1.5%–1.9% return** (`~98.5%` churn within 180 days).
- **Campaign objective:** Rather than mailing coupons to all customers, a retention team typically targets the **top 10% most likely to return** (`retention_decile == 1`). Models are therefore evaluated on `lift_retained_at_10pct`, `pr_auc_retained` (minority class), `roc_auc`, `brier`, and `log_loss`.
- **Late-2018 truncation:** Delivered orders end on `2018-08-29` (`2018-09` and `2018-10` have `0` delivered orders). All prediction horizons end on or before `2018-08-27`.

## Leakage-Free Temporal Design
- **Observation cutoff (`t_obs`):** `first_delivered_ts + 7 days` per `customer_unique_id` (by which `93.41%` of review answers have arrived and immediate split-cart orders stay inside the observation window).
- **Target (`churned`):** `1` if the customer places **no subsequent delivered order** in `(t_obs, t_obs + 180 days]`, else `0` (`retained = 1`).
- **Strict temporal splits (zero customer overlap across splits, `50,112` customers total):**
  - `train`: `2017-01-01` .. `2017-09-30` (`22,972` customers, `1.89%` retained)
  - `val`: `2017-10-01` .. `2017-12-31` (`15,439` customers, `1.50%` retained)
  - `test`: `2018-01-01` .. `2018-02-28` (`11,701` customers, `1.49%` retained)
- **Feature safeguards:** All order events are filtered to `order_purchase_timestamp <= t_obs`, review answers strictly to `review_answer_timestamp <= t_obs`, `olist_geolocation_dataset` (`261,831` duplicate rows) is deduplicated by zip median before computing Haversine distances, and `TargetEncoder` / `CategoryPriceRatioTransformer` fit strictly on `train`.

## Project Structure
```text
churn-olist/
├── data/raw/                      # 9 Olist CSV files (gitignored)
├── data/processed/                # Generated cohorts, features, model bundle, metrics (gitignored)
├── notebooks/
│   ├── 00_setup_check.ipynb       # CSV load & shape smoke check
│   ├── 01_eda.ipynb               # Schema, nulls, keys, timeline, and repeat-gap EDA
│   ├── 02_target_and_splits.ipynb # Temporal cohort & split verification
│   ├── 03_features.ipynb          # Leakage-free feature build & audit
│   ├── 04_modeling.ipynb          # Baseline, ablation, and model comparison on val
│   └── 05_evaluation.ipynb        # Held-out test evaluation, deciles, segments, SHAP
├── src/
│   ├── targets.py                 # SplitConfig & temporal cohort builder
│   ├── features.py                # Strictly pre-t_obs feature engineering
│   ├── modeling.py                # Preprocessor, metrics & ensemble builder
│   ├── train.py                   # End-to-end CLI training script
│   └── predict.py                 # CLI inference & top-10% targeting output
├── tests/
│   └── test_pipeline.py           # Unit & temporal-leakage invariant tests
├── PROJECT_LOG.md                 # Complete chronological process & mistake log
└── requirements.txt               # Frozen project dependencies (Python 3.10+)
```

## Setup & Usage (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name churn-olist --display-name "churn-olist"
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

### Train & Evaluate End-to-End
```powershell
python -m src.train --raw-dir data/raw --out-dir data/processed
# Optional: also refit a deployment bundle (production_model.joblib) on train+val after frozen test evaluation
python -m src.train --raw-dir data/raw --out-dir data/processed --refit-train-val
```

### Score Customers & Flag Top-10% Retention Targets
```powershell
python -m src.predict --model data/processed/best_model.joblib --features data/processed/customer_features.csv --split test --out data/processed/test_predictions.csv
```

### Run Unit & Leakage-Invariant Tests
```powershell
python -m unittest discover -s tests -v
```

## Final Model & Held-Out Baseline Progression (`ensemble_rf_brf_xgb`)
Soft-voting ensemble (`0.40 * RandomForest + 0.25 * CalibratedBalancedRF + 0.20 * XGBoost + 0.15 * CalibratedWeightedXGB`) fit strictly on `train`:
- **Validation (`val`, `n=15,439`, `231` retained = `1.50%`):** `roc_auc = 0.5965`, `pr_auc_retained = 0.0251`, `brier = 0.0147`, `log_loss = 0.0773`, `recall_retained@10% = 21.65%`, **`lift_retained@10% = 2.17x`**
- **Optional `train+val` refit (`production_model.joblib`, `--refit-train-val`):** `roc_auc = 0.5752`, `pr_auc_retained = 0.0193`, `pr_auc_churned = 0.9880`, `brier = 0.0146`, `log_loss = 0.0771`, `recall_retained@10% = 15.52%`, **`lift_retained@10% = 1.55x`** on `test`

### Held-Out `test` Comparison (`n=11,701`, `174` retained = `1.49%`) with 95% Stratified Bootstrap CIs (`2,000` resamples)
| Model | Feature Set | ROC-AUC (95% CI) | PR-AUC Retained (95% CI) | Recall@10% | Lift@10% (95% CI) |
|---|---|---:|---:|---:|---:|
| `dummy_prior` | None (prior only) | `0.5000` | `0.0149` | `8.05%` | `0.80x` (ties) |
| `rfm_logreg` | 3 RFM features | `0.5457` `[0.5040, 0.5878]` | `0.0173` `[0.0151, 0.0224]` | `10.34%` | `1.03x` `[0.63x, 1.55x]` |
| `logreg_te100` | 68 features + TargetEncoder | `0.5641` `[0.5218, 0.6079]` | `0.0192` `[0.0163, 0.0277]` | `10.92%` | `1.09x` `[0.69x, 1.61x]` |
| `rf_te50` | 68 features (single RF) | `0.5771` `[0.5354, 0.6183]` | `0.0190` `[0.0165, 0.0245]` | `14.37%` | `1.44x` `[0.92x, 2.01x]` |
| **`ensemble_rf_brf_xgb`** | **68 features (4-model blend)** | **`0.5920`** `[0.5516, 0.6334]` | **`0.0201`** `[0.0174, 0.0257]` | **`14.94%`** | **`1.49x`** `[0.98x, 2.07x]` |

## Limitations & Signal Ceiling
1. **Low natural signal in Olist:** Olist captures single-order marketplace transactions without browse/clickstream, email engagement, or loyalty-program telemetry. Once split-cart repeats (`<= t_obs`) and temporal leakage are removed, `~98.5%` of buyers never return within 180 days, yielding a realistic ceiling around `~0.59–0.61` ROC-AUC (`rfm_logreg` achieves only `0.5457` ROC-AUC / `1.03x` lift).
2. **Small held-out positive count (`174` retained -> `26` hits in Decile 1):** Every single customer moving in or out of the top 10% changes `test` lift by `~0.06x`. Consequently, while global ranking (`ROC-AUC 95% CI [0.5516, 0.6334]`, `PR-AUC 95% CI [0.0174, 0.0257]` vs `0.0149` base rate) is statistically above random, the top-decile `lift@10%` 95% CI (`[0.98x, 2.07x]`) touches `1.0x`, and the `1.49x` vs `1.55x` (`train+val` refit) difference represents 1 customer of sampling noise.
3. **Validation selection optimism & seasonal drift:** Selecting `ensemble_rf_brf_xgb` for its `2.17x` validation lift on Q4 2017 (`val`, `231` positives, holiday peak) over-estimates held-out Q1 2018 (`test`) lift (`1.49x`), though the ensemble still cleanly beats minimal RFM (`1.03x`), linear logistic regression (`1.09x`), and the single `rf_te50` learner (`0.5771` ROC-AUC / `1.44x` lift).

For the full chronological record of experiments, mistakes caught, and design changes, see [PROJECT_LOG.md](PROJECT_LOG.md).
