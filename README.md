# `churn-olist` — Customer Churn Prediction on Olist Brazilian E-Commerce

End-to-end, leakage-free customer churn prediction pipeline on the public Olist Brazilian E-Commerce dataset (`olistbr/brazilian-ecommerce`), framed around **top-decile retention campaign targeting**.

## Business Framing & Key Data Findings
- **Severe class imbalance:** Out of `96,096` unique customers (`customer_unique_id`), only **3.00%** (`2,801 / 93,358`) place a repeat delivered order, and **~98.5%** churn within 180 days of their first delivery.
- **Campaign objective:** Rather than mailing coupons to all customers, a retention team typically targets the **top 10% most likely to return** (`retention_decile == 1`). Models are therefore evaluated on `lift_retained_at_10pct`, `pr_auc_retained` (minority class), `roc_auc`, `brier`, and `log_loss`.
- **Same-day repeat purchases:** `29.55%` (`922 / 3,120`) of delivered repeat gaps occur within `<= 1` day (split checkouts).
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

## Final Model (`ensemble_rf_brf_xgb`)
Soft-voting ensemble (`0.40 * RandomForest + 0.25 * CalibratedBalancedRF + 0.20 * XGBoost + 0.15 * CalibratedWeightedXGB`) fit on `train` (after fixing causal `seller_cum_orders` across raw order history):
- **Validation (`val`):** `roc_auc = 0.5965`, `pr_auc_retained = 0.0251`, `brier = 0.0147`, `log_loss = 0.0773`, `recall_retained@10% = 21.65%`, **`lift_retained@10% = 2.17x`**
- **Held-out `test`:** `roc_auc = 0.5920`, `pr_auc_retained = 0.0201`, `pr_auc_churned = 0.9891`, `brier = 0.0146`, `log_loss = 0.0773`, `recall_retained@10% = 14.94%`, **`lift_retained@10% = 1.49x`**
- **Optional `train+val` refit (`production_model.joblib`, `--refit-train-val`):** `roc_auc = 0.5752`, `pr_auc_retained = 0.0193`, `pr_auc_churned = 0.9880`, `brier = 0.0146`, `log_loss = 0.0771`, `recall_retained@10% = 15.52%`, **`lift_retained@10% = 1.55x`** on `test`

For the full chronological record of experiments, mistakes caught, and design changes, see [PROJECT_LOG.md](PROJECT_LOG.md).
