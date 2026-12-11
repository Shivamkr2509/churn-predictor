"""CLI inference entry point for scoring Olist customers and flagging top-decile retention targets."""

from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import pandas as pd

from src.modeling import HIGH_CAT_COLS, ID_META_COLS, LOW_CAT_COLS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score customer churn probabilities and retention campaign deciles.")
    parser.add_argument("--model", type=Path, default=Path("data/processed/best_model.joblib"), help="Path to saved joblib bundle.")
    parser.add_argument("--features", type=Path, default=Path("data/processed/customer_features.csv"), help="Path to customer features CSV.")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"], help="Which split to score.")
    parser.add_argument("--out", type=Path, default=Path("data/processed/test_predictions.csv"), help="Output predictions CSV path.")
    return parser.parse_args()


def score_customers(model_path: Path, features_path: Path, split: str = "test") -> pd.DataFrame:
    """Load saved bundle, score customer rows, and assign retention targeting deciles."""
    bundle = joblib.load(model_path)
    drop_cols = tuple(bundle["drop_cols"])
    pipeline = bundle["pipeline"]

    df = pd.read_csv(features_path)
    if split != "all":
        df = df[df["split"] == split].copy()
    df = df.reset_index(drop=True)

    low_cats = [c for c in LOW_CAT_COLS if c in df.columns and c not in drop_cols]
    high_cats = [c for c in HIGH_CAT_COLS if c in df.columns and c not in drop_cols]
    for col in set(low_cats + high_cats):
        df[col] = df[col].fillna("unknown").astype(str)

    excluded = ID_META_COLS | set(drop_cols)
    feature_cols = [c for c in df.columns if c not in excluded]

    p_churn = pipeline.predict_proba(df[feature_cols])[:, 1]
    p_retain = 1.0 - p_churn

    out = df[["customer_unique_id", "anchor_order_id", "t_obs", "split"]].copy()
    out["p_churn"] = p_churn
    out["p_retain"] = p_retain
    out["retention_decile"] = pd.qcut(
        out["p_retain"].rank(method="first", ascending=False),
        q=10,
        labels=range(1, 11),
    ).astype(int)
    out["target_top_10pct"] = (out["retention_decile"] == 1).astype(int)
    return out


def main() -> None:
    args = parse_args()
    preds = score_customers(model_path=args.model, features_path=args.features, split=args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    preds.to_csv(args.out, index=False)
    print(f"Saved {len(preds)} predictions to {args.out}")
    print(f"Top-10% campaign targets flagged: {int(preds['target_top_10pct'].sum())} ({preds['target_top_10pct'].mean():.1%})")


if __name__ == "__main__":
    main()
