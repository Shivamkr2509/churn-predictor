"""Preprocessing, evaluation metrics, and model training utilities for Olist churn."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder
from imblearn.ensemble import BalancedRandomForestClassifier
from xgboost import XGBClassifier


ID_META_COLS = {
    "customer_unique_id",
    "anchor_order_id",
    "first_purchase_ts",
    "first_delivered_ts",
    "t_obs",
    "horizon_end",
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "customer_city",
    "split",
    "retained",
    "churned",
}

LOW_CAT_COLS = [
    "customer_state",
    "top_category_en",
    "primary_payment_type",
    "primary_seller_state",
    "zip1",
]

HIGH_CAT_COLS = [
    "primary_seller_id",
    "top_product_id",
    "customer_city_clean",
    "zip2",
    "top_category_en",
]


class CategoryPriceRatioTransformer(BaseEstimator, TransformerMixin):
    """Add price_vs_cat_med computed strictly from training category medians."""

    def __init__(self, cat_col: str = "top_category_en", price_col: str = "mean_item_price") -> None:
        self.cat_col = cat_col
        self.price_col = price_col

    def fit(self, X: pd.DataFrame, y: Any = None) -> "CategoryPriceRatioTransformer":
        self.cat_medians_ = X.groupby(self.cat_col)[self.price_col].median().to_dict()
        self.global_median_ = float(X[self.price_col].median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        cat_med = out[self.cat_col].map(self.cat_medians_).fillna(self.global_median_)
        out["price_vs_cat_med"] = out[self.price_col] / np.where(cat_med > 0, cat_med, self.global_median_)
        return out


def load_feature_splits(
    features_path: Path,
    drop_cols: tuple[str, ...] = ("purchase_month",),
) -> tuple[dict[str, tuple[pd.DataFrame, np.ndarray]], list[str], list[str], list[str]]:
    """Load customer_features.csv and return splits plus numeric, low-card, and high-card columns."""
    df = pd.read_csv(features_path)
    low_cats = [c for c in LOW_CAT_COLS if c in df.columns and c not in drop_cols]
    high_cats = [c for c in HIGH_CAT_COLS if c in df.columns and c not in drop_cols]
    excluded = ID_META_COLS | set(drop_cols) | set(low_cats) | set(high_cats)
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in excluded]

    for c in set(low_cats + high_cats):
        df[c] = df[c].fillna("unknown").astype(str)

    feature_cols = list(dict.fromkeys(num_cols + low_cats + high_cats))
    splits: dict[str, tuple[pd.DataFrame, np.ndarray]] = {}
    for split_name in ("train", "val", "test"):
        sub = df[df["split"] == split_name]
        splits[split_name] = (sub[feature_cols].copy(), sub["churned"].to_numpy(dtype=int))

    return splits, num_cols, low_cats, high_cats


def make_preprocessor(
    num_cols: list[str],
    low_cat_cols: list[str],
    high_cat_cols: list[str] | None = None,
    scale_numeric: bool = False,
    te_smooth: float = 50.0,
) -> Pipeline:
    """Create a train-only fittable preprocessing pipeline with TargetEncoder for high-card columns."""
    num_cols_plus = list(num_cols) + ["price_vs_cat_med"]
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=25,
                    sparse_output=False,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", num_pipe, num_cols_plus),
        ("low_cat", cat_pipe, low_cat_cols),
    ]
    if high_cat_cols:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        transformers.append(("te", TargetEncoder(smooth=te_smooth, cv=cv), high_cat_cols))

    col_tx = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([("cat_price_ratio", CategoryPriceRatioTransformer()), ("cols", col_tx)])


def evaluate_churn_predictions(
    y_true_churned: np.ndarray,
    p_churned: np.ndarray,
    top_frac: float = 0.10,
) -> dict[str, float]:
    """Compute ranking, calibration, and minority-class targeting metrics."""
    p_clipped = np.clip(p_churned, 1e-6, 1.0 - 1e-6)
    y_retained = 1 - y_true_churned
    p_retained = 1.0 - p_clipped

    roc_auc = float(roc_auc_score(y_true_churned, p_clipped))
    pr_auc_churned = float(average_precision_score(y_true_churned, p_clipped))
    pr_auc_retained = float(average_precision_score(y_retained, p_retained))
    brier = float(brier_score_loss(y_true_churned, p_clipped))
    ll = float(log_loss(y_true_churned, p_clipped))

    k = max(1, int(len(y_retained) * top_frac))
    top_idx = np.argsort(p_retained)[::-1][:k]
    base_ret_rate = float(y_retained.mean())
    top_ret_recall = float(y_retained[top_idx].sum() / max(1, y_retained.sum()))
    top_ret_lift = float(y_retained[top_idx].mean() / base_ret_rate) if base_ret_rate > 0 else 0.0

    return {
        "roc_auc": roc_auc,
        "pr_auc_retained": pr_auc_retained,
        "pr_auc_churned": pr_auc_churned,
        "brier": brier,
        "log_loss": ll,
        "recall_retained_at_10pct": top_ret_recall,
        "lift_retained_at_10pct": top_ret_lift,
    }


def build_final_ensemble(
    num_cols: list[str],
    low_cat_cols: list[str],
    high_cat_cols: list[str],
    pos_weight_ratio: float,
    cv_splits: int = 3,
    n_jobs: int = -1,
) -> VotingClassifier:
    """Build the locked-in ensemble_rf_brf_xgb soft-voting classifier."""
    rf_pipe = Pipeline(
        [
            ("prep", make_preprocessor(num_cols, low_cat_cols, high_cat_cols, scale_numeric=False, te_smooth=50.0)),
            ("clf", RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=30, random_state=42, n_jobs=n_jobs)),
        ]
    )
    brf_platt = CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("prep", make_preprocessor(num_cols, low_cat_cols, high_cat_cols, scale_numeric=False, te_smooth=50.0)),
                ("clf", BalancedRandomForestClassifier(n_estimators=400, max_depth=8, min_samples_leaf=30, random_state=42, n_jobs=n_jobs)),
            ]
        ),
        method="sigmoid",
        cv=cv_splits,
    )
    xgb_pipe = Pipeline(
        [
            ("prep", make_preprocessor(num_cols, low_cat_cols, high_cat_cols, scale_numeric=False, te_smooth=50.0)),
            (
                "clf",
                XGBClassifier(
                    n_estimators=250,
                    max_depth=3,
                    learning_rate=0.03,
                    min_child_weight=30,
                    subsample=0.8,
                    colsample_bytree=0.7,
                    reg_lambda=20.0,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=n_jobs,
                ),
            ),
        ]
    )
    xgb_wt_platt = CalibratedClassifierCV(
        estimator=Pipeline(
            [
                ("prep", make_preprocessor(num_cols, low_cat_cols, high_cat_cols, scale_numeric=False, te_smooth=50.0)),
                (
                    "clf",
                    XGBClassifier(
                        n_estimators=250,
                        max_depth=3,
                        learning_rate=0.03,
                        min_child_weight=30,
                        subsample=0.8,
                        colsample_bytree=0.7,
                        reg_lambda=20.0,
                        scale_pos_weight=pos_weight_ratio,
                        eval_metric="logloss",
                        random_state=42,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        ),
        method="sigmoid",
        cv=cv_splits,
    )
    return VotingClassifier(
        estimators=[("rf", rf_pipe), ("brf", brf_platt), ("xgb", xgb_pipe), ("xgb_wt", xgb_wt_platt)],
        voting="soft",
        weights=[0.40, 0.25, 0.20, 0.15],
    )


RFM_BASELINE_COLS = ["recency_at_obs_days", "obs_total_orders", "total_spend"]


def build_rfm_logreg_baseline(max_iter: int = 1000) -> Pipeline:
    """Minimal 3-feature RFM + logistic regression baseline without TargetEncoder."""
    rfm_prep = ColumnTransformer(
        transformers=[
            (
                "rfm",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                RFM_BASELINE_COLS,
            )
        ],
        remainder="drop",
    )
    return Pipeline([("prep", rfm_prep), ("clf", LogisticRegression(max_iter=max_iter, random_state=42))])


def bootstrap_churn_metrics(
    y_true_churned: np.ndarray,
    p_churned: np.ndarray,
    n_bootstrap: int = 2000,
    top_frac: float = 0.10,
    ci: float = 0.95,
    random_state: int = 42,
) -> dict[str, tuple[float, float, float]]:
    """Return stratified bootstrap point estimates and percentile CIs for key test metrics."""
    y_arr = np.asarray(y_true_churned, dtype=int)
    p_arr = np.asarray(p_churned, dtype=float)
    point = evaluate_churn_predictions(y_arr, p_arr, top_frac=top_frac)

    pos_idx = np.flatnonzero(y_arr == 0)  # retained minority class
    neg_idx = np.flatnonzero(y_arr == 1)  # churned majority class
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both retained (0) and churned (1) samples are required for stratified bootstrap.")

    rng = np.random.default_rng(random_state)
    metric_names = ("roc_auc", "pr_auc_retained", "recall_retained_at_10pct", "lift_retained_at_10pct")
    samples: dict[str, list[float]] = {m: [] for m in metric_names}

    for _ in range(n_bootstrap):
        b_idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        m = evaluate_churn_predictions(y_arr[b_idx], p_arr[b_idx], top_frac=top_frac)
        for name in metric_names:
            samples[name].append(m[name])

    alpha = (1.0 - ci) / 2.0
    low_q, high_q = 100.0 * alpha, 100.0 * (1.0 - alpha)
    return {
        name: (
            point[name],
            float(np.percentile(samples[name], low_q)),
            float(np.percentile(samples[name], high_q)),
        )
        for name in metric_names
    }
