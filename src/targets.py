"""Leakage-free churn target definition and temporal split builder."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


@dataclass(frozen=True)
class SplitConfig:
    """Temporal cohort boundaries and churn horizon configuration."""

    obs_delay_days: int = 7
    churn_horizon_days: int = 180
    train_start: str = "2017-01-01"
    train_end: str = "2017-09-30 23:59:59"
    val_start: str = "2017-10-01"
    val_end: str = "2017-12-31 23:59:59"
    test_start: str = "2018-01-01"
    test_end: str = "2018-02-28 23:59:59"
    clean_data_end: str = "2018-08-29 23:59:59"


def load_delivered_orders(raw_dir: Path) -> pd.DataFrame:
    """Load delivered orders joined with customer_unique_id."""
    orders = pd.read_csv(
        raw_dir / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    customers = pd.read_csv(
        raw_dir / "olist_customers_dataset.csv",
        usecols=["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_city", "customer_state"],
    )
    merged = orders.merge(customers, on="customer_id", how="left")
    delivered = merged[
        (merged["order_status"] == "delivered")
        & (merged["order_delivered_customer_date"].notna())
    ].copy()
    return delivered.sort_values(["customer_unique_id", "order_purchase_timestamp"]).reset_index(drop=True)


def build_churn_cohort(raw_dir: Path, config: SplitConfig = SplitConfig()) -> pd.DataFrame:
    """Build unique-customer cohort with observation cutoff t_obs, churn label, and temporal split.

    Unit of observation: each customer_unique_id whose first delivered order yields
    an observation timestamp t_obs = first_delivered_date + obs_delay_days within
    [train_start, test_end].

    Target definition:
      churned = 1 if the customer places NO subsequent delivered order in
      (t_obs, t_obs + churn_horizon_days], else 0.
    """
    delivered = load_delivered_orders(raw_dir)

    first_orders = (
        delivered.groupby("customer_unique_id", as_index=False)
        .first()
        .rename(
            columns={
                "order_id": "anchor_order_id",
                "order_purchase_timestamp": "first_purchase_ts",
                "order_delivered_customer_date": "first_delivered_ts",
            }
        )
    )
    first_orders["t_obs"] = first_orders["first_delivered_ts"] + pd.Timedelta(days=config.obs_delay_days)
    first_orders["horizon_end"] = first_orders["t_obs"] + pd.Timedelta(days=config.churn_horizon_days)

    # Keep only cohorts whose full churn horizon fits cleanly before late-August 2018 truncation.
    max_obs_ts = pd.Timestamp(config.test_end)
    min_obs_ts = pd.Timestamp(config.train_start)
    cohort = first_orders[
        (first_orders["t_obs"] >= min_obs_ts)
        & (first_orders["t_obs"] <= max_obs_ts)
    ].copy()

    # Verify horizon_end never crosses clean_data_end.
    assert (cohort["horizon_end"] <= pd.Timestamp(config.clean_data_end)).all(), (
        "Cohort horizon_end exceeds clean_data_end!"
    )

    orders_with_obs = delivered[["customer_unique_id", "order_id", "order_purchase_timestamp"]].merge(
        cohort[["customer_unique_id", "t_obs", "horizon_end"]],
        on="customer_unique_id",
        how="inner",
    )
    future_orders = orders_with_obs[
        (orders_with_obs["order_purchase_timestamp"] > orders_with_obs["t_obs"])
        & (orders_with_obs["order_purchase_timestamp"] <= orders_with_obs["horizon_end"])
    ]
    retained_ids = set(future_orders["customer_unique_id"].unique())

    cohort["retained"] = cohort["customer_unique_id"].isin(retained_ids).astype(int)
    cohort["churned"] = 1 - cohort["retained"]

    # Assign strict temporal splits by t_obs.
    cohort["split"] = ""
    cohort.loc[
        (cohort["t_obs"] >= pd.Timestamp(config.train_start))
        & (cohort["t_obs"] <= pd.Timestamp(config.train_end)),
        "split",
    ] = "train"
    cohort.loc[
        (cohort["t_obs"] >= pd.Timestamp(config.val_start))
        & (cohort["t_obs"] <= pd.Timestamp(config.val_end)),
        "split",
    ] = "val"
    cohort.loc[
        (cohort["t_obs"] >= pd.Timestamp(config.test_start))
        & (cohort["t_obs"] <= pd.Timestamp(config.test_end)),
        "split",
    ] = "test"

    validate_cohort_splits(cohort)

    keep_cols = [
        "customer_unique_id",
        "anchor_order_id",
        "first_purchase_ts",
        "first_delivered_ts",
        "t_obs",
        "horizon_end",
        "customer_zip_code_prefix",
        "customer_city",
        "customer_state",
        "split",
        "retained",
        "churned",
    ]
    return cohort[keep_cols].sort_values(["t_obs", "customer_unique_id"]).reset_index(drop=True)


def validate_cohort_splits(cohort: pd.DataFrame) -> None:
    """Enforce zero duplicate customers, complete split assignment, and temporal ordering."""
    assert cohort["customer_unique_id"].is_unique, "Duplicate customer_unique_id found!"
    assert set(cohort["split"].unique()) == {"train", "val", "test"}, (
        f"Unexpected splits: {cohort['split'].unique()}"
    )
    train_max = cohort.loc[cohort["split"] == "train", "t_obs"].max()
    val_min = cohort.loc[cohort["split"] == "val", "t_obs"].min()
    val_max = cohort.loc[cohort["split"] == "val", "t_obs"].max()
    test_min = cohort.loc[cohort["split"] == "test", "t_obs"].min()
    assert train_max < val_min, f"Train/Val t_obs overlap: {train_max} >= {val_min}"
    assert val_max < test_min, f"Val/Test t_obs overlap: {val_max} >= {test_min}"


def save_churn_cohort(raw_dir: Path, out_path: Path, config: SplitConfig = SplitConfig()) -> pd.DataFrame:
    """Build, validate, and persist the customer churn cohort CSV."""
    cohort = build_churn_cohort(raw_dir=raw_dir, config=config)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(out_path, index=False)
    return cohort
