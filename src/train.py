"""CLI training entry point for the Olist customer churn prediction pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.features import save_customer_features
from src.modeling import (
    build_final_ensemble,
    evaluate_churn_predictions,
    load_feature_splits,
)
from src.targets import SplitConfig, save_churn_cohort


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build cohort/features and train the Olist churn ensemble.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"), help="Directory containing raw Olist CSVs.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"), help="Directory for processed outputs and model.")
    parser.add_argument(
        "--skip-feature-build",
        action="store_true",
        help="Reuse existing customer_features.csv instead of rebuilding from raw CSVs.",
    )
    parser.add_argument(
        "--refit-train-val",
        action="store_true",
        help="After train->val evaluation, also refit on train+val and save production_model.joblib.",
    )
    return parser.parse_args()


def train_and_evaluate(
    features_path: Path,
    out_dir: Path,
    refit_train_val: bool = False,
    cv_splits: int = 3,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Train ensemble_rf_brf_xgb on train (and optionally train+val), save artifacts, and return metrics."""
    drop_cols = ("purchase_month",)
    splits, num_cols, low_cats, high_cats = load_feature_splits(features_path, drop_cols=drop_cols)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    out_dir.mkdir(parents=True, exist_ok=True)

    pos_weight_ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    print(f"[3/3] Fitting ensemble_rf_brf_xgb on train (n={len(X_train)}, features={X_train.shape[1]}) ...")
    model = build_final_ensemble(
        num_cols, low_cats, high_cats, pos_weight_ratio=pos_weight_ratio, cv_splits=cv_splits, n_jobs=n_jobs
    )
    model.fit(X_train, y_train)

    val_metrics = evaluate_churn_predictions(y_val, model.predict_proba(X_val)[:, 1])
    test_metrics = evaluate_churn_predictions(y_test, model.predict_proba(X_test)[:, 1])

    model_path = out_dir / "best_model.joblib"
    joblib.dump({"model_name": "ensemble_rf_brf_xgb", "drop_cols": drop_cols, "pipeline": model}, model_path)
    print(f"Saved train-only model bundle to: {model_path}")

    metric_rows = [{"split": "val", **val_metrics}, {"split": "test", **test_metrics}]

    if refit_train_val:
        X_tv = pd.concat([X_train, X_val], axis=0, ignore_index=True)
        y_tv = np.concatenate([y_train, y_val])
        tv_weight_ratio = float((y_tv == 0).sum() / max(1, (y_tv == 1).sum()))
        print(f"[refit] Refitting ensemble_rf_brf_xgb on train+val (n={len(X_tv)}) ...")
        prod_model = build_final_ensemble(
            num_cols, low_cats, high_cats, pos_weight_ratio=tv_weight_ratio, cv_splits=cv_splits, n_jobs=n_jobs
        )
        prod_model.fit(X_tv, y_tv)
        prod_test_metrics = evaluate_churn_predictions(y_test, prod_model.predict_proba(X_test)[:, 1])

        prod_path = out_dir / "production_model.joblib"
        joblib.dump(
            {"model_name": "ensemble_rf_brf_xgb_train_val", "drop_cols": drop_cols, "pipeline": prod_model},
            prod_path,
        )
        print(f"Saved train+val production bundle to: {prod_path}")
        metric_rows.append({"split": "test_after_train_val_refit", **prod_test_metrics})

    metrics_df = pd.DataFrame(metric_rows).set_index("split")
    metrics_df.to_csv(out_dir / "ensemble_metrics.csv")
    return metrics_df


def main() -> None:
    args = parse_args()
    cohort_path = args.out_dir / "customer_cohort_splits.csv"
    features_path = args.out_dir / "customer_features.csv"

    if not args.skip_feature_build or not features_path.exists():
        print(f"[1/3] Building temporal cohort splits from {args.raw_dir} ...")
        save_churn_cohort(raw_dir=args.raw_dir, out_path=cohort_path, config=SplitConfig())
        print(f"[2/3] Building leakage-free customer features -> {features_path} ...")
        save_customer_features(raw_dir=args.raw_dir, cohort_path=cohort_path, out_path=features_path)
    else:
        print(f"[1-2/3] Reusing existing feature table: {features_path}")

    metrics_df = train_and_evaluate(
        features_path=features_path,
        out_dir=args.out_dir,
        refit_train_val=args.refit_train_val,
    )
    print(metrics_df.round(4).to_string())


if __name__ == "__main__":
    main()
