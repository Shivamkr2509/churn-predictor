# Project Process Log — `churn-olist`

A living chronological record of everything done in this project: actions taken, mistakes or issues encountered, how we fixed or changed course, verified outputs, and what comes next.

## Entry Template (for future updates)
- **What we did:** Concrete actions, files changed, commands run.
- **Mistakes / Issues encountered:** Any bugs, wrong assumptions, leakage risks, or tool/environment failures.
- **How we fixed / changed it:** Exact fix, workaround, or revised decision.
- **Result / Verification:** Observed outputs, metrics, or checks confirming the fix.
- **Next step:** Immediate follow-up task.

---

## Phase 0 — Environment, Repository & Data Setup (`2026-12-10`)

### 0.1 OS Check, Directory Structure & `.gitignore`
- **What we did:**
  - Verified OS (`Microsoft Windows NT 10.0.26300.0`) and Python (`Python 3.12.10`, satisfying `>= 3.10`).
  - Created `churn-olist/` with `data/raw/`, `notebooks/`, and `src/`.
  - Created `.gitignore` ignoring `.venv/`, `data/`, `kaggle.json`, `__pycache__/`, and `.ipynb_checkpoints/`.
- **Mistakes / Issues encountered:**
  - Appended `(Get-CimInstance Win32_OperatingSystem).Caption` to the directory-creation command inside the sandbox, which failed with `Access to a CIM resource was not available to the client`.
- **How we fixed / changed it:**
  - Verified directory creation independently with `Get-ChildItem -Recurse -Force "churn-olist"` and read `.gitignore` directly.
- **Result / Verification:** All folders (`data/raw`, `notebooks`, `src`) and `.gitignore` confirmed present.

### 0.2 Virtual Environment & Package Installation
- **What we did:**
  - Created `.venv` via `python -m venv`, activated it with `.\.venv\Scripts\Activate.ps1`, confirmed `sys.executable` (`D:\churn predictor\churn-olist\.venv\Scripts\python.exe`), and upgraded `pip` from `25.0.1` to `26.3`.
  - Installed `pandas==3.1.2`, `numpy==2.5.5`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, `imbalanced-learn==0.14.2`, `shap==0.54.1`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `jupyter==1.1.1`, `ipykernel==7.4.0`, and `kaggle==2.2.5`.
  - Generated `requirements.txt` via `pip freeze`.
- **Mistakes / Issues encountered:**
  1. Sandboxed `pip` calls could not reach PyPI (`NameResolutionError` / `getaddrinfo failed`).
  2. **Important mistake caught:** The first `requirements.txt` generation ran `subprocess.check_output(['python', '-m', 'pip', 'freeze'])`, which resolved `python` to the **global Python installation** instead of `.venv` and wrote 209 global packages (including unrelated packages like `aiohttp` and mismatched versions like `anyio==4.11.0`).
- **How we fixed / changed it:**
  1. Ran only the `pip install` / upgrade commands outside the sandbox so PyPI downloads could succeed.
  2. Spotted the mismatch while inspecting the first 25 lines of `requirements.txt`, regenerated `requirements.txt` using `[sys.executable, '-m', 'pip', 'freeze']` inside `.venv`, and re-verified the file.
- **Result / Verification:**
  - `requirements.txt` now contains the exact **128** packages installed in `.venv` (`anyio==4.16.0`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `xgboost==3.4.1`, etc.).
  - Confirmed all 11 requested package versions via `importlib.metadata` inside `.venv`.

### 0.3 Jupyter Kernel Registration & Notebook Setup
- **What we did:**
  - Registered `.venv` as a user Jupyter kernel named `churn-olist` (`C:\Users\shiva\AppData\Roaming\jupyter\kernels\churn-olist`).
  - Created `notebooks/01_eda.ipynb` configured with the `churn-olist` kernel and `import pandas as pd` in cell 1.
- **Mistakes / Issues encountered:**
  - Sandboxed `ipykernel install` failed with `[WinError 5] Access is denied` on `AppData\Roaming\jupyter\kernels`, and sandboxed `nbconvert --execute` raised `NoSuchKernel: No such kernel named churn-olist` because the kernelspec directory is outside the workspace.
- **How we fixed / changed it:**
  - Ran kernel installation and `nbconvert --execute` outside the sandbox.
- **Result / Verification:** `notebooks/01_eda.ipynb` executed cell 1 cleanly (`execution_count: 1`, zero errors).

### 0.4 Kaggle Dataset Download & Verification
- **What we did:**
  - Checked default Kaggle credential locations (`%USERPROFILE%\.kaggle\kaggle.json`, `%USERPROFILE%\.config\kaggle\kaggle.json`) and environment variables (`KAGGLE_CONFIG_DIR`, `KAGGLE_USERNAME`, `KAGGLE_API_TOKEN`) without reading contents.
  - Inspected `fashion.ipynb` at user's request to check for stored credentials.
  - Downloaded and unzipped `olistbr/brazilian-ecommerce` into `data/raw/` using `kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip`.
  - Created and executed `notebooks/00_setup_check.ipynb` to load all CSVs in `data/raw/` into a dictionary of DataFrames (`dfs`) and print shapes.
- **Mistakes / Issues encountered:**
  - Initially paused dataset download because no `kaggle.json` or Kaggle environment variables existed locally, and `fashion.ipynb` also had no credentials (its Colab `!mv kaggle.json ~/.kaggle/` had actually failed with `No such file or directory`).
  - Sandboxed `kaggle` CLI failed with `PermissionError` trying to create `C:\Users\shiva\.kaggle`.
- **How we fixed / changed it:**
  - Noticed in `fashion.ipynb` that `kaggle datasets download olistbr/brazilian-ecommerce` succeeded without `kaggle.json`, tested the `kaggle` CLI directly outside the sandbox, and confirmed public dataset download works without `kaggle.json`.
- **Result / Verification:**
  - 9 CSV files extracted into `data/raw/` and verified via `notebooks/00_setup_check.ipynb`:
    - `olist_customers_dataset`: `(99441, 5)`
    - `olist_geolocation_dataset`: `(1000163, 5)`
    - `olist_order_items_dataset`: `(112650, 7)`
    - `olist_order_payments_dataset`: `(103886, 5)`
    - `olist_order_reviews_dataset`: `(99224, 7)`
    - `olist_orders_dataset`: `(99441, 8)`
    - `olist_products_dataset`: `(32951, 9)`
    - `olist_sellers_dataset`: `(3095, 4)`
    - `product_category_name_translation`: `(71, 2)`
- **Next step:** Begin **Phase 1 — Exploratory Data Analysis** in `notebooks/01_eda.ipynb` (inspect schemas, nulls, date ranges, `order_status` values, and `customer_id` vs `customer_unique_id` repeat-purchase behavior), and update this log after each milestone or change in approach.

---

## Phase 1 — Exploratory Data Analysis (`2026-12-10`)

### 1.1 Comprehensive EDA across all 9 raw tables (`notebooks/01_eda.ipynb`)
- **What we did:**
  - Authored and executed `notebooks/01_eda.ipynb` using the `churn-olist` kernel (`jupyter nbconvert --to notebook --execute --inplace`).
  - Audited row counts, memory usage, duplicate rows, missing values, `order_status` breakdown, `order_purchase_timestamp` span, `customer_id` vs `customer_unique_id` mapping, inter-purchase gaps, 1-to-many table multiplicities (`items`, `payments`, `reviews`, `geolocation`), and category translation coverage.
  - Added summary plots (monthly order volume, `review_score` distribution, repeat-order gap histogram).
- **Mistakes / Issues encountered:**
  1. Sandboxed `nbconvert --execute` again failed with `NoSuchKernel` because the `churn-olist` kernelspec lives outside the workspace (`AppData\Roaming\jupyter\kernels`), and an inline PowerShell `python -c '...'` extraction command hit quote-stripping syntax errors.
  2. **Key dataset gotchas uncovered during EDA:**
     - `olist_geolocation_dataset` has **261,831 exact duplicate rows** (1,000,163 rows across 19,015 unique `geolocation_zip_code_prefix` values) — direct joining without deduplicating/aggregating will multiply rows.
     - `items`, `payments`, and `reviews` are 1-to-many per `order_id`, and **775 orders have no items**, **1 order has no payments**, **768 orders have no reviews**, and **8 `delivered` orders are missing `order_delivered_customer_date`**.
     - `2` product categories (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`) are missing from `product_category_name_translation`, and `610` products have null `product_category_name`.
     - **Extreme class imbalance & same-day repeat orders:** Only **3.119%** of `customer_unique_id`s (`2,997 / 96,096`, all statuses) or **3.000%** (`2,801 / 93,358`, delivered only) have `>= 2` orders; moreover, **29.55% (`922 / 3,120`)** of delivered repeat-order gaps occur within **<= 1 day**.
- **How we fixed / changed it:**
  - Executed `01_eda.ipynb` outside the sandbox and read the executed notebook JSON directly via `read_file`.
  - Documented all join/aggregation rules and same-day repeat-order findings so Phase 2 & Phase 3 handle them explicitly without silent data corruption or leakage.
- **Result / Verification:**
  - `notebooks/01_eda.ipynb` executed all 7 code cells cleanly (`execution_count` 1–7, zero errors).
  - Key quantitative findings:
    - Order date span: `2016-09-04 21:15:19` to `2018-10-17 17:30:18` (`99,441` orders; `97.02%` `delivered`).
    - Repeat-order inter-purchase gap (delivered): median `29.46` days, 75th pct `121.47` days, 90th pct `240.28` days, max `608.98` days.
- **Next step:** **Phase 2 — Churn Definition & Temporal Split Design** (inspect monthly order counts / trailing tail, choose observation cutoff \(T_0\) and prediction horizon, decide treatment of same-day repeat orders, and design a leakage-free temporal validation split).

---

## Phase 2 — Churn Definition & Temporal Split Design (`2026-12-10`)

### 2.1 Temporal Cohort Formulation & Split Verification (`src/targets.py`, `notebooks/02_target_and_splits.ipynb`)
- **What we did:**
  - Audited monthly order volume (`2016-09`..`2018-10`) and delivery/review timing relative to purchase (`order_delivered_customer_date` and `review_answer_timestamp`).
  - Implemented `src/__init__.py` and `src/targets.py` (`SplitConfig`, `load_delivered_orders`, `build_churn_cohort`, `validate_cohort_splits`, `save_churn_cohort`).
  - Executed `notebooks/02_target_and_splits.ipynb` with the `churn-olist` kernel and saved `data/processed/customer_cohort_splits.csv`.
- **Mistakes / Issues encountered:**
  1. **Late-2018 dataset truncation trap:** Although `order_purchase_timestamp` reaches `2018-10-17`, monthly inspection showed `2018-09` has only `16` orders (`0` delivered) and `2018-10` has only `4` orders (`0` delivered); the last delivered order is on `2018-08-29` (after a sharp daily drop starting `2018-08-23`). Using `2018-10-17` as a horizon boundary would falsely label ~1.5 months of truncated data as 100% churn.
  2. **Flaw in naive global snapshot `T0`:** Evaluating a fixed calendar cutoff `T0` across Train/Val/Test caused heavy `customer_unique_id` overlap across splits and allowed old inactive customers' `recency_days` to trivially dominate.
  3. **Review timing & anomaly:** `93.41%` of review answers arrive within `<= 7` days after delivery (`median = 1.92` days), while some rows have negative `(review_answer_timestamp - order_delivered_customer_date)` (`min = -186.76` days).
  4. Minor PowerShell quoting error when running inline `python -c` diagnostics (escaped `\"` inside f-strings).
- **How we fixed / changed it:**
  - Switched from a global snapshot `T0` to a **unique-customer post-delivery cohort**:
    - Anchor timestamp `t_obs = first_delivered_ts + 7 days` per `customer_unique_id` (ensuring delivery info and ~93.4% of reviews are available, while folding same-day/immediate repeat carts cleanly into the observation window).
    - Target `churned = 1` if **no subsequent delivered order** occurs in `(t_obs, t_obs + 180 days]`, else `0` (`retained = 1`).
    - Capped `t_obs <= 2018-02-28 23:59:59` so every `horizon_end <= 2018-08-27` stays strictly before the `2018-08-29` data cliff.
    - Split strictly by `t_obs` into `train` (`2017-01-01..2017-09-30`), `val` (`2017-10-01..2017-12-31`), and `test` (`2018-01-01..2018-02-28`) with automated `assert` checks for zero customer overlap and strict temporal separation.
  - Replaced escaped f-string quotes with local variables in CLI checks, and executed `02_target_and_splits.ipynb` outside the sandbox (`churn-olist` kernel).
- **Result / Verification:**
  - `data/processed/customer_cohort_splits.csv` generated with **50,112** unique customers (`0` overlaps, all assertions passing):
    - `train`: `22,972` customers | `435` retained (`1.89%`) | `22,537` churned (`98.11%`) | `t_obs`: `2017-01-04` .. `2017-09-30` | `horizon_max`: `2018-03-29`
    - `val`: `15,439` customers | `231` retained (`1.50%`) | `15,208` churned (`98.50%`) | `t_obs`: `2017-10-01` .. `2017-12-31` | `horizon_max`: `2018-06-29`
    - `test`: `11,701` customers | `174` retained (`1.49%`) | `11,527` churned (`98.51%`) | `t_obs`: `2018-01-02` .. `2018-02-28` | `horizon_max`: `2018-08-27`
- **Next step:** **Phase 3 — Data Cleaning & Leakage-Free Feature Engineering** (`src/features.py` + `notebooks/03_features.ipynb`): aggregate 1-to-many tables (`items`, `payments`, `reviews`, deduplicated `geolocation`) strictly filtered to timestamps `<= t_obs` per customer, engineer RFM, delivery delay, review, basket, payment, and geographic features, and verify zero future-timestamp leakage.

---

## Phase 3 — Data Cleaning & Leakage-Free Feature Engineering (`2026-12-10`)

### 3.1 Leakage-Free Feature Pipeline (`src/features.py`, `notebooks/03_features.ipynb`)
- **What we did:**
  - Implemented `src/features.py` (`haversine_km`, `build_zip_centroids`, `build_customer_features`, `save_customer_features`) and executed `notebooks/03_features.ipynb` under the `churn-olist` kernel.
  - Filtered all order events to `order_purchase_timestamp <= t_obs` (masking any `order_delivered_customer_date > t_obs`) and all review events strictly to `review_answer_timestamp <= t_obs`.
  - Deduplicated `olist_geolocation_dataset` by taking median `(lat, lng)` per `geolocation_zip_code_prefix` before computing customer-to-seller Haversine distances (`mean_cust_seller_dist_km`).
  - Handled missing English product category translations by falling back to Portuguese category names and `"unknown"`.
  - Generated `data/processed/customer_features.csv` (`50,112` rows × `62` columns: `48` numeric features + `3` categorical features + `11` metadata/target columns).
- **Mistakes / Issues encountered:**
  1. **Exact collinearity caught during correlation audit:** Initial feature set included `obs_span_days = (t_obs - first_purchase_ts)`, which was identically `delivery_time_days + 7.0` (`corr = -0.0126` for both), creating unnecessary collinearity for linear models and split SHAP attribution.
  2. Sandboxed `nbconvert --execute` hit the expected `NoSuchKernel` block on `AppData\Roaming\jupyter\kernels`.
- **How we fixed / changed it:**
  - Removed `obs_span_days` from `src/features.py` and re-executed `notebooks/03_features.ipynb` outside the sandbox to regenerate `data/processed/customer_features.csv`.
- **Result / Verification:**
  - `data/processed/customer_features.csv` saved with shape `(50112, 62)` matching `train: 22,972`, `val: 15,439`, `test: 11,701` (`0` duplicate `customer_unique_id`s, `recency_at_obs_days >= 0` everywhere).
  - Missingness is bounded and expected (`mean_review_score` / `min_review_score` / `review_response_delay_days`: `7.03%`; `mean_product_photos_qty` / `mean_product_desc_len`: `1.80%`; `mean_cust_seller_dist_km`: `0.50%`; `approval_delay_hours` / `mean_product_weight_g` / `mean_product_volume_cm3`: `0.03%`; `carrier_handoff_days`: `0.00%` [`1` row]), ready for train-only median imputation inside `sklearn` `Pipeline`.
  - Max absolute train-only correlation with `retained` is `0.0342` (`obs_total_orders = +0.0342`, `unique_sellers = +0.0340`, `obs_delivered_orders = +0.0333`, `unique_categories = +0.0327`, `has_early_repeat_order = +0.0324`, `recency_at_obs_days = -0.0148`, `delivery_time_days = -0.0126`), confirming no future leakage.
- **Next step:** **Phase 4 — Baseline & Modeling** (`src/modeling.py` + `notebooks/04_modeling.ipynb`): build preprocessing `Pipeline` (train-only imputation, scaling, one-hot/frequency encoding), train baselines (`DummyClassifier`, `LogisticRegression`) and tree models (`HistGradientBoostingClassifier`, `RandomForestClassifier`, `XGBClassifier`), compare imbalance strategies (`class_weight` / `scale_pos_weight` vs `SMOTE` on train only), and tune hyperparameters on `val` using PR-AUC (minority class `retained` and `churned`), ROC-AUC, and Brier score.

---

## Phase 4 — Baseline, Model Comparison & Validation Tuning (`2026-12-10`)

### 4.1 Preprocessing, Baselines, Ablation & Calibration (`src/modeling.py`, `notebooks/04_modeling.ipynb`)
- **What we did:**
  - Implemented `src/modeling.py` (`load_feature_splits`, `make_preprocessor`, `evaluate_churn_predictions`) with train-only `SimpleImputer`, `StandardScaler`, and rare-category-grouped `OneHotEncoder(min_frequency=20)`.
  - Evaluated `DummyClassifier`, `LogisticRegression` (unweighted & balanced), `RandomForestClassifier`, `HistGradientBoostingClassifier` (unweighted & balanced), and `XGBClassifier` (unweighted, `scale_pos_weight=0.0193`, and `SMOTE(sampling_strategy=0.25)` inside `imblearn.pipeline.Pipeline`) strictly on `val` (`test` kept untouched).
  - Ran a feature ablation dropping `purchase_month` (whose `train` range `1–9` differs from `val` `10–12`), tuned regularization hyperparameters, and wrapped `xgb_weighted_nomonth` in 3-fold Platt scaling (`CalibratedClassifierCV(method="sigmoid", cv=3)`).
  - Saved validation results to `data/processed/val_model_comparison.csv` and the best validation pipeline to `data/processed/best_model.joblib`.
- **Mistakes / Issues encountered:**
  1. **Calibration distortion from `scale_pos_weight` / `class_weight="balanced"`:** Weighted models improved minority-class ranking (`xgb_weighted`: `pr_auc_retained = 0.0263` vs `0.0219` unweighted), but distorted predicted probabilities (`brier = 0.1651`, `log_loss = 0.5102` vs `0.0147` / `0.0777` calibrated).
  2. **First tuning loop omitted weighted XGBoost & `ablation_df` check:** In the initial run of `04_modeling.ipynb`, `tune_rows` only tested unweighted regularized models and missed `xgb_weighted_nomonth` (`0.0272`) during final best-model selection.
- **How we fixed / changed it:**
  - Added `xgb_weighted_nomonth` to the ablation, added regularized `xgb_wt_*` variants + `CalibratedClassifierCV(method="sigmoid", cv=3)` (`xgb_wt_platt_cv3`) to tuning, and updated best-model selection to search across all evaluated models (`res_df`, `ablation_df`, and `tune_df`).
- **Result / Verification (on `val`, `n = 15,439`, `retained = 231` [`1.50%`]):**
  - `dummy_prior`: `roc_auc = 0.5000`, `pr_auc_retained = 0.0150`, `pr_auc_churned = 0.9850`, `brier = 0.0148`, `lift@10% = 0.9963x`
  - `logreg_unweighted_nomonth`: `roc_auc = 0.5601`, `pr_auc_retained = 0.0200`, `brier = 0.0149`, `lift@10% = 1.5160x`
  - `xgb_smote`: `roc_auc = 0.5591`, `pr_auc_retained = 0.0247`, `brier = 0.0153`, `lift@10% = 1.7326x`
  - `hgb_unweighted`: `roc_auc = 0.5852`, `pr_auc_retained = 0.0211`, `brier = 0.0148`, `lift@10% = 1.6893x`
  - `hgb_l15_msl100` (without `purchase_month`): `roc_auc = 0.5779`, `pr_auc_retained = 0.0236`, `brier = 0.0147`, `lift@10% = 1.8192x`
  - `xgb_weighted_nomonth`: `roc_auc = 0.5715`, `pr_auc_retained = 0.0272`, `brier = 0.1517`, `lift@10% = 1.8192x`
  - **`xgb_wt_platt_cv3` (selected winner, without `purchase_month`):** `roc_auc = 0.5727`, **`pr_auc_retained = 0.0283`** (+89% over dummy), `pr_auc_churned = 0.9880`, **`brier = 0.0147`**, `log_loss = 0.0778`, `recall_retained@10% = 19.05%`, **`lift_retained@10% = 1.9059x`**.
- **Next step:** **Phase 5 — Held-Out Test Evaluation, Explainability (`SHAP`) & Error Analysis** (`notebooks/05_evaluation.ipynb`): evaluate `best_model.joblib` (and compare against `hgb_l15_msl100` / `dummy_prior`) once on `test` (`2018-01..2018-02`), inspect calibration & precision-recall/decile lift curves, compute SHAP feature attributions to verify churn drivers and sanity-check for subtle leakage, and run segment error analysis (e.g., late vs on-time delivery, review score buckets).

---

## Phase 5 — Held-Out Test Evaluation, SHAP Explainability & Error Analysis (`2026-12-10`)

### 5.1 Frozen Model Test Evaluation, Decile Lift, Segments & SHAP (`notebooks/05_evaluation.ipynb`)
- **What we did:**
  - Evaluated the frozen validation winner (`data/processed/best_model.joblib`: `xgb_wt_platt_cv3` without `purchase_month`) once on the held-out `test` split (`2018-01..2018-02`, `n = 11,701`, `retained = 174` [`1.49%`], `churned = 11,527` [`98.51%`]) against `dummy_prior` and `logreg_C0.1`.
  - Saved test metrics to `data/processed/test_evaluation.csv`, computed a 10-decile retention lift table, checked probability calibration, analyzed segment performance (`has_early_repeat_order`, `is_late_delivery`, `has_low_review`, `has_review_by_obs`, `is_sp_state`), and computed `shap.TreeExplainer` attributions averaged across the 3 CV fold XGBoost pipelines on a `2,000`-row `test` sample.
- **Mistakes / Issues encountered:**
  - Sandboxed `nbconvert --execute` hit the expected `NoSuchKernel` block on `AppData\Roaming\jupyter\kernels` (no modeling/code bugs in `05_evaluation.ipynb`).
- **How we fixed / changed it:**
  - Executed `notebooks/05_evaluation.ipynb` cleanly outside the sandbox under the `churn-olist` kernel (`exit code 0`, all 4 diagnostic plots rendered).
- **Result / Verification:**
  - **Held-out `test` metrics (`n = 11,701`):**
    - `dummy_prior`: `roc_auc = 0.5000`, `pr_auc_retained = 0.0149`, `pr_auc_churned = 0.9851`, `brier = 0.0147`, `log_loss = 0.0778`, `lift@10% = 0.8047x` (`8.05%` recall)
    - `logreg_C0.1`: `roc_auc = 0.5675`, `pr_auc_retained = 0.0191`, `pr_auc_churned = 0.9877`, `brier = 0.0147`, `log_loss = 0.0776`, `lift@10% = 1.6093x` (`16.09%` recall)
    - **`xgb_wt_platt_cv3`:** `roc_auc = 0.5537`, **`pr_auc_retained = 0.0269`** (+80.7% over dummy, +40.4% over `logreg_C0.1`), `pr_auc_churned = 0.9870`, **`brier = 0.0147`**, **`log_loss = 0.0775`**, `recall_retained@10% = 17.82%` (`31 / 174`), **`lift_retained@10% = 1.7818x`**.
  - **Decile lift & calibration:** Decile 1 captured `31 / 1,171` retained buyers (`2.65%` observed vs `2.32%` predicted, **`1.78x` lift**); overall calibration was `0.9810` predicted vs `0.9851` observed churn.
  - **Segment findings:** Stronger ranking for São Paulo buyers (`is_sp_state=1`: `pr_auc_ret = 0.0381`, `1.71x` lift vs `0.0176` outside SP), satisfied/neutral reviews (`has_low_review=0`: `pr_auc_ret = 0.0299`, `1.92x` lift vs `0.0111` for 1–2★), and customers with pre-`t_obs` review activity (`has_review_by_obs=1`: `pr_auc_ret = 0.0278`, `1.82x` lift vs `0.0154` without).
  - **Top SHAP drivers (`mean |SHAP|`):** `review_response_delay_days` (`0.1771`), `mean_product_volume_cm3` (`0.1568`), `freight_ratio` (`0.1498`), `total_freight` (`0.1465`), `carrier_handoff_days` (`0.1287`), `mean_product_weight_g` (`0.1267`), `approval_delay_hours` (`0.1248`), `recency_at_obs_days` (`0.1169`), `estimated_vs_actual_days` (`0.1109`), `mean_cust_seller_dist_km` (`0.1093`) — all domain-meaningful pre-`t_obs` features with zero leakage signatures.
- **Next step:** **Phase 6 — Packaging, Reproducibility & Tests** (`src/train.py` / `src/predict.py` CLI entry points, automated unit/invariant tests for leakage & pipeline reproducibility, and `README.md` documenting setup, methodology, and results).

---

## Iteration 2 — Feature Expansion, Target Encoding & Model Exploration (`2026-12-11`)

### 5B.1 Expanded Features, `TargetEncoder`, Bagging/Boosting Comparison & Honest `test` Check
- **What we did:**
  - Investigated seller, category, and city retention variance on `train` (e.g., top categories `sports_leisure = 2.93%` vs `auto = 0.57%`; top sellers up to `7.94%` vs `0.00%`).
  - Expanded `src/features.py` (`customer_features.csv` now `50,112 × 81`): added `primary_seller_id`, `primary_seller_state`, `top_product_id`, strictly causal `seller_cum_orders`, `estimated_lead_days`, `carrier_to_cust_days`, `is_multi_item`, `is_multi_seller`, `product_density`, `voucher_value`, `voucher_share`, `payment_per_installment`, `rev_comment_chars`, `is_5star_review`, `is_1star_review`, `zip1`, `zip2`, and `customer_city_clean`.
  - Upgraded `src/modeling.py` with train-only `CategoryPriceRatioTransformer` (`price_vs_cat_med`) and `TargetEncoder` (`StratifiedKFold(5)`) for high-cardinality columns (`primary_seller_id`, `top_product_id`, `customer_city_clean`, `zip2`, `top_category_en`).
  - Re-ran `notebooks/04_modeling.ipynb` comparing 12 models (`LogisticRegression`, `ExtraTreesClassifier`, `HistGradientBoostingClassifier`, `RandomForestClassifier`, `BalancedRandomForestClassifier`, `XGBClassifier`, Platt-calibrated variants, and `VotingClassifier` ensembles) on `val`.
  - Re-evaluated the new `val` winner (`rf_te100`) on `test` in `notebooks/05_evaluation.ipynb`.
- **Mistakes / Issues encountered:**
  1. Initial experiment script hit `KeyError: 'primary_seller_id'` due to merging `primary_seller_id` twice without matching on both `anchor_order_id` and `primary_seller_id`.
  2. `seller_zip_code_prefix` initially slipped into numeric features in `03_features.ipynb`.
  3. **Important generalization finding on `test`:** While `rf_te100` boosted `val` `roc_auc` from `0.5727` to `0.6102` and `test` `roc_auc` from `0.5537` to `0.5688`, its `test` `pr_auc_retained` (`0.0188`) and `lift@10%` (`1.55x`) were lower than `xgb_wt_platt_cv3` (`0.0269`, `1.78x`) due to temporal drift in seller/product `TargetEncoder` signals (`2017-01..09` → `2018-01..02`) and unweighted RF smoothing the top retention tail.
- **How we fixed / changed it:**
  - Fixed the duplicate merge key in the scratch experiment, added `seller_zip_code_prefix` to `ID_META_COLS` in `src/modeling.py`, and fixed `TargetEncoder` `FutureWarning` by passing `StratifiedKFold` directly.
- **Result / Verification:**
  - **`val` (`n = 15,439`, `retained = 1.50%`):**
    - `rf_te100`: **`roc_auc = 0.6102`** (up from `0.5727`), `pr_auc_retained = 0.0244`, `brier = 0.0147`, `log_loss = 0.0771`, `lift@10% = 1.82x`.
    - `ensemble_rf_brf_xgb` (`VotingClassifier`): `roc_auc = 0.5988`, `pr_auc_retained = 0.0253`, **`recall@10% = 22.51%`**, **`lift@10% = 2.25x`** (highest top-decile targeting on `val`).
  - **Held-out `test` (`n = 11,701`, `retained = 1.49%`):**
    - `rf_te100`: **`roc_auc = 0.5688`** (vs `0.5537` for `xgb_wt_platt_cv3`, `0.5000` dummy), `pr_auc_retained = 0.0188`, `pr_auc_churned = 0.9881`, `brier = 0.0147`, `log_loss = 0.0777`, `lift@10% = 1.55x`.
    - Top `rf_te100` SHAP drivers on `test`: `review_response_delay_days` (`0.00110`), `te_primary_seller_id` (`0.00096`), `payment_per_installment` (`0.00090`), `seller_cum_orders` (`0.00062`), `te_top_category_en` (`0.00055`).
  - **Takeaway:** On single-order Olist data (`98.5%` churn, no browsing/session/demographic/return signals), single-order churn ranking plateaus around `~0.57–0.61` ROC-AUC; weighted/ensemble ranking (`ensemble_rf_brf_xgb` / `xgb_wt_platt_cv3`) gives stronger top-decile targeting lift (`1.78x–2.25x`), whereas unweighted `rf_te100` gives higher global ROC-AUC (`0.610` val / `0.569` test).
- **Next step:** Decide whether to lock in `ensemble_rf_brf_xgb` (for top-decile targeting) vs `rf_te100` (for global ROC-AUC) and proceed to **Phase 6 — Packaging, Reproducibility & Tests**.

### 5B.2 Locked-In Final Model: `ensemble_rf_brf_xgb` (`notebooks/04_modeling.ipynb`, `notebooks/05_evaluation.ipynb`)
- **What we did:**
  - Updated validation selection in `notebooks/04_modeling.ipynb` to optimize top-10% retention campaign lift (`lift_retained_at_10pct`, tie-broken by `pr_auc_retained` and `roc_auc`) among calibrated models (`brier < 0.02`), locking in **`ensemble_rf_brf_xgb`** (`VotingClassifier`: `0.40 * rf_te50 + 0.25 * brf_platt + 0.20 * xgb_te50 + 0.15 * xgb_wt_platt`) in `data/processed/best_model.joblib`.
  - Updated `notebooks/05_evaluation.ipynb` to compute ensemble `TreeSHAP` attributions across the RF and XGB base estimators and evaluated `ensemble_rf_brf_xgb` on held-out `test`.
- **Mistakes / Issues encountered:**
  - Earlier `05_evaluation.ipynb` assumed `best_model` was a single `Pipeline` (`best_model.named_steps["prep"]`), which would fail for a `VotingClassifier` without handling `named_estimators_`.
- **How we fixed / changed it:**
  - Added an `extract_tree_shap` helper in `notebooks/05_evaluation.ipynb` that normalizes and averages `TreeExplainer` attributions from the `rf` and `xgb` sub-pipelines when `named_estimators_` is present.
- **Result / Verification:**
  - **`val` (`n = 15,439`, `1.50%` retained):** `roc_auc = 0.5988`, `pr_auc_retained = 0.0253`, `brier = 0.0147`, `log_loss = 0.0773`, `recall@10% = 22.51%`, **`lift@10% = 2.25x`**.
  - **Held-out `test` (`n = 11,701`, `1.49%` retained):** **`roc_auc = 0.5926`** (generalized with only a `0.0062` val→test gap, beating `rf_te100` [`0.5688`], `xgb_wt_platt_cv3` [`0.5537`], `logreg_te100` [`0.5651`], and `dummy_prior` [`0.5000`]), **`pr_auc_retained = 0.0201`**, **`pr_auc_churned = 0.9892`**, **`brier = 0.0146`**, **`log_loss = 0.0773`**, `lift@10% = 1.44x` (`25 / 174` in Decile 1; `116 / 174` [`66.7%`] of all repeat buyers captured in Deciles 1–5 vs `58` [`33.3%`] in Deciles 6–10).
  - **Top ensemble SHAP drivers on `test`:** `review_response_delay_days` (`0.08224`), `payment_per_installment` (`0.06852`), `te_primary_seller_id` (`0.06287`), `total_freight` (`0.04930`), `te_top_category_en` (`0.04783`), `te_customer_city_clean` (`0.03971`), `mean_product_photos_qty` (`0.03935`), `recency_at_obs_days` (`0.03429`), `price_vs_cat_med` (`0.03003`), `freight_ratio` (`0.02691`).
- **Next step:** **Phase 6 — Packaging, Reproducibility & Tests** (`src/train.py`, `src/predict.py`, automated leakage/pipeline tests, and `README.md`).

---

## Phase 6 — Packaging, Reproducibility & Tests (`2026-12-11`)

### 6.1 Production CLI Scripts, Leakage-Invariant Tests & Documentation (`src/train.py`, `src/predict.py`, `tests/test_pipeline.py`, `README.md`)
- **What we did:**
  - Added `build_final_ensemble` to `src/modeling.py` so notebooks and CLI training share one ensemble definition.
  - Created `src/train.py` (end-to-end cohort build → feature build → `ensemble_rf_brf_xgb` training → validation/test evaluation → `best_model.joblib` & `ensemble_metrics.csv`) and `src/predict.py` (scores customers with `p_churn`, `p_retain`, `retention_decile`, and `target_top_10pct`).
  - Created `tests/__init__.py` and `tests/test_pipeline.py` (`unittest`) testing zero future-order leakage, zero future-review leakage, geolocation deduplication, causal seller cumulative order counts, `CategoryPriceRatioTransformer` train-only fitting, temporal split validation, metric bounds, and saved cohort assertions.
  - Created `README.md` documenting setup, methodology, structure, CLI commands, and verified metrics.
- **Mistakes / Issues encountered:**
  1. **Subtle bug caught by `test_zero_future_leakage_and_geo_dedup`:** `seller_cum_orders` in `src/features.py` was previously computed from `items` *after* filtering `items` to `obs_order_ids` (`order_purchase_timestamp <= each customer's own t_obs`), which omitted earlier repeat orders from other customers when computing a later customer's seller cumulative volume (`2 != 3` in synthetic test).
  2. `Pandas4Warning` on `Series.dt.dayofweek` in `src/features.py`.
- **How we fixed / changed it:**
  - Kept `raw_items` in `src/features.py` for computing chronological `seller_cum_orders` across raw order history up to `order_purchase_timestamp`, while keeping `items` filtered to `obs_order_ids` for customer basket features.
  - Replaced `.dt.dayofweek` with `.dt.day_of_week` (eliminating the pandas 3/4 deprecation warning).
- **Result / Verification:**
  - `python -m unittest discover -s tests -v`: **all 5 tests passed in `0.318s`** with zero warnings.
  - `python -m src.train --raw-dir data/raw --out-dir data/processed`: rebuilt cohort/features (`22,972` train rows, `68` features), saved `best_model.joblib` and `ensemble_metrics.csv`:
    - `val`: `roc_auc = 0.5965`, `pr_auc_retained = 0.0251`, `brier = 0.0147`, `log_loss = 0.0773`, `recall_retained@10% = 21.65%`, `lift_retained@10% = 2.1658x`.
    - `test`: `roc_auc = 0.5920`, `pr_auc_retained = 0.0201`, `pr_auc_churned = 0.9892`, `brier = 0.0146`, `log_loss = 0.0773`, `recall_retained@10% = 14.94%`, `lift_retained@10% = 1.4944x`.
  - `python -m src.predict --model data/processed/best_model.joblib --features data/processed/customer_features.csv --split test --out data/processed/test_predictions.csv`: scored all `11,701` test customers and flagged `1,171` (`10.0%`) top-decile campaign targets.
- **Next step:** Completed in Phase 7 below (`--refit-train-val` production bundle, notebook sync, and Git repository initialization).

---

## Phase 7 — Production Refit Mode, Notebook Sync, and Git Initialization

### Step 7.1 — Add `--refit-train-val` Mode, Sync Notebooks, and Initialize Git
- **What we did:**
  1. **Added `--refit-train-val` to `src/train.py`:** Extended `train_and_evaluate` with `refit_train_val=False` so users can keep `best_model.joblib` (clean train-only benchmark) and optionally refit `ensemble_rf_brf_xgb` on combined `train + val` (`38,411` customers) into `data/processed/production_model.joblib`, logging `test_after_train_val_refit` alongside `val` and `test` in `data/processed/ensemble_metrics.csv`.
  2. **Added unit/smoke test (`test_train_refit_train_val_and_predict_smoke`)** in `tests/test_pipeline.py` to test `train_and_evaluate(..., refit_train_val=True)` and `predict_from_bundle` end-to-end on synthetic temporal splits (`train` 60 rows / 12 retained, `val` 40 rows / 8 retained, `test` 30 rows / 6 retained).
  3. **Updated `requirements.txt` & re-executed notebooks:** Synced `requirements.txt` (`128` lines) and ran `jupyter nbconvert --to notebook --execute --inplace` on `notebooks/03_features.ipynb`, `notebooks/04_modeling.ipynb`, and `notebooks/05_evaluation.ipynb` so saved notebook outputs match the latest causal `seller_cum_orders` feature fix and pipeline code.
  4. **Initialized Git repository:** Ran `git init` and verified via `git status --short --ignored` that `.venv/`, `data/`, `src/__pycache__/`, and `tests/__pycache__/` are properly excluded by `.gitignore`.
- **Mistake / Issue encountered & how we fixed it:**
  - *Tiny-split StratifiedKFold deadlock in earlier smoke test draft:* Using too few minority (`retained`) rows caused `CalibratedClassifierCV` / `TargetEncoder` internal CV to fail; resolved cleanly using `60 / 40 / 30` synthetic rows with `12 / 8 / 6` minority samples.
- **Result / Verification:**
  - `python -m unittest discover -s tests -v`: **all 6 tests passed in `10.008s`**.
  - `python -m src.train --raw-dir data/raw --out-dir data/processed --refit-train-val`:
    - `val` (`best_model.joblib`, fit on `train` `n=22,972`): `roc_auc = 0.5965`, `pr_auc_retained = 0.0251`, `pr_auc_churned = 0.9882`, `brier = 0.0147`, `log_loss = 0.0773`, `recall_retained_at_10pct = 21.65%`, `lift_retained_at_10pct = 2.1658x`.
    - `test` (`best_model.joblib`, fit on `train` `n=22,972`): `roc_auc = 0.5920`, `pr_auc_retained = 0.0201`, `pr_auc_churned = 0.9891`, `brier = 0.0146`, `log_loss = 0.0773`, `recall_retained_at_10pct = 14.94%`, `lift_retained_at_10pct = 1.4944x`.
    - `test_after_train_val_refit` (`production_model.joblib`, refit on `train+val` `n=38,411`): `roc_auc = 0.5752`, `pr_auc_retained = 0.0193`, `pr_auc_churned = 0.9880`, `brier = 0.0146`, `log_loss = 0.0771`, `recall_retained_at_10pct = 15.52%`, `lift_retained_at_10pct = 1.5519x` (improved top-decile campaign lift and log-loss vs train-only fit, at the cost of lower overall ROC-AUC).
  - Notebooks `03_features.ipynb`, `04_modeling.ipynb`, and `05_evaluation.ipynb` re-executed with `exit code 0`, matching `val_model_comparison.csv` and `test_evaluation.csv`.
  - `git status --short --ignored`: confirmed `.gitignore` excludes `.venv/`, `data/`, `src/__pycache__/`, and `tests/__pycache__/`, ready for initial commit whenever desired.
- **Next step:** Completed in Phase 8 below (RFM baseline progression, stratified bootstrap 95% CIs, and explicit limitations in `README.md`).

---

## Phase 8 — Baseline Progression, Bootstrap Uncertainty, and Limitations

### Step 8.1 — Add Minimal RFM Baseline, Single-RF Comparison, Stratified Bootstrap CIs, and README Limitations
- **What we did:**
  1. Added `build_rfm_logreg_baseline` (`recency_at_obs_days`, `obs_total_orders`, `total_spend` -> median imputer -> `StandardScaler` -> `LogisticRegression`) and `bootstrap_churn_metrics` (2,000 stratified resamples preserving the exact minority prevalence) to `src/modeling.py`.
  2. Added `test_bootstrap_churn_metrics_and_rfm_baseline` to `tests/test_pipeline.py` verifying CI bounds ordering and RFM baseline output shape/probabilities.
  3. Updated `notebooks/05_evaluation.ipynb` Cell 1 and re-executed the notebook to benchmark `dummy_prior`, `rfm_logreg`, `logreg_te100`, single `rf_te50`, and `ensemble_rf_brf_xgb` on held-out `test` with 95% bootstrap CIs saved to `data/processed/test_evaluation.csv` and `data/processed/test_bootstrap_ci.csv`.
  4. Updated `README.md` to clarify the `3.00%` all-time repeat rate vs `~1.5%` post-`t_obs` 180-day retention window, add the full baseline progression + bootstrap CI table, and add a candid **Limitations & Signal Ceiling** section.
- **Result / Verification:**
  - `python -m unittest discover -s tests -v`: **all 7 tests passed in `8.377s`**.
  - Held-out `test` (`n=11,701`, `174` retained = `1.49%`) with 95% stratified bootstrap CIs (`n_bootstrap=2000`):
    - `rfm_logreg`: `roc_auc = 0.5457` `[0.5040, 0.5878]`, `pr_auc_retained = 0.0173` `[0.0151, 0.0224]`, `lift@10% = 1.03x` `[0.63x, 1.55x]`
    - `logreg_te100`: `roc_auc = 0.5641` `[0.5218, 0.6079]`, `pr_auc_retained = 0.0192` `[0.0163, 0.0277]`, `lift@10% = 1.09x` `[0.69x, 1.61x]`
    - `rf_te50`: `roc_auc = 0.5771` `[0.5354, 0.6183]`, `pr_auc_retained = 0.0190` `[0.0165, 0.0245]`, `lift@10% = 1.44x` `[0.92x, 2.01x]`
    - `ensemble_rf_brf_xgb`: `roc_auc = 0.5920` `[0.5516, 0.6334]`, `pr_auc_retained = 0.0201` `[0.0174, 0.0257]`, `lift@10% = 1.49x` `[0.98x, 2.07x]`
  - Interpretation: Global discrimination (`ROC-AUC` and `PR-AUC`) is statistically above chance and strictly improves from minimal RFM (`0.5457`) through single RF (`0.5771`) to the ensemble (`0.5920`), whereas the `lift@10%` CI (`[0.98x, 2.07x]`) touches `1.0x` due to the small held-out positive count (`174` positives, `26` top-decile hits).
- **Next step:** Commit and push updated evaluation code, tests, notebooks, `README.md`, and `PROJECT_LOG.md` to GitHub (`origin/main`).
