"""Leakage-free customer feature engineering for Olist churn prediction."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SOUTHEAST_STATES = {"SP", "RJ", "MG", "ES"}


def haversine_km(lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series) -> pd.Series:
    """Vectorized Haversine distance in kilometers."""
    r = 6371.0
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def build_zip_centroids(raw_dir: Path) -> pd.DataFrame:
    """Deduplicate geolocation by taking median lat/lng per zip prefix."""
    geo = pd.read_csv(
        raw_dir / "olist_geolocation_dataset.csv",
        usecols=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
    )
    centroids = (
        geo.groupby("geolocation_zip_code_prefix", as_index=False)[["geolocation_lat", "geolocation_lng"]]
        .median()
        .rename(
            columns={
                "geolocation_zip_code_prefix": "zip_prefix",
                "geolocation_lat": "lat",
                "geolocation_lng": "lng",
            }
        )
    )
    return centroids


def build_customer_features(raw_dir: Path, cohort_path: Path) -> pd.DataFrame:
    """Build strictly pre-t_obs customer features matching cohort_path row-for-row."""
    cohort = pd.read_csv(
        cohort_path,
        parse_dates=["first_purchase_ts", "first_delivered_ts", "t_obs", "horizon_end"],
    )
    cohort_keys = cohort[["customer_unique_id", "t_obs", "first_purchase_ts", "first_delivered_ts"]].copy()

    # 1. Load orders + customers, strictly keep orders purchased <= customer's t_obs.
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
        usecols=["customer_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"],
    )
    orders_cust = orders.merge(customers, on="customer_id", how="inner")
    orders_obs = orders_cust.merge(cohort_keys, on="customer_unique_id", how="inner")
    orders_obs = orders_obs[orders_obs["order_purchase_timestamp"] <= orders_obs["t_obs"]].copy()

    # Never read delivery timestamps that occur after t_obs.
    deliv_after_obs = orders_obs["order_delivered_customer_date"] > orders_obs["t_obs"]
    orders_obs.loc[deliv_after_obs, "order_delivered_customer_date"] = pd.NaT

    obs_order_ids = set(orders_obs["order_id"].unique())

    # 2. Order-activity features within observation window <= t_obs.
    orders_obs["is_delivered_obs"] = (orders_obs["order_status"] == "delivered").astype(int)
    orders_obs["is_failed_obs"] = orders_obs["order_status"].isin(["canceled", "unavailable"]).astype(int)

    order_agg = (
        orders_obs.groupby("customer_unique_id", as_index=False)
        .agg(
            obs_total_orders=("order_id", "nunique"),
            obs_delivered_orders=("is_delivered_obs", "sum"),
            obs_failed_orders=("is_failed_obs", "sum"),
            last_purchase_ts_obs=("order_purchase_timestamp", "max"),
        )
    )
    order_agg["has_early_repeat_order"] = (order_agg["obs_delivered_orders"] >= 2).astype(int)

    # Anchor order logistics features (anchor order was delivered before t_obs by definition).
    anchor_orders = orders_obs[orders_obs["order_id"].isin(cohort["anchor_order_id"])].copy()
    anchor_orders["approval_delay_hours"] = (
        (anchor_orders["order_approved_at"] - anchor_orders["order_purchase_timestamp"]).dt.total_seconds() / 3600.0
    ).clip(lower=0.0)
    anchor_orders["carrier_handoff_days"] = (
        (anchor_orders["order_delivered_carrier_date"] - anchor_orders["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    anchor_orders["delivery_time_days"] = (
        (anchor_orders["order_delivered_customer_date"] - anchor_orders["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    anchor_orders["estimated_vs_actual_days"] = (
        (anchor_orders["order_delivered_customer_date"] - anchor_orders["order_estimated_delivery_date"]).dt.total_seconds() / 86400.0
    )
    anchor_orders["is_late_delivery"] = (
        anchor_orders["order_delivered_customer_date"] > anchor_orders["order_estimated_delivery_date"]
    ).astype(int)
    anchor_orders["late_days_positive"] = anchor_orders["estimated_vs_actual_days"].clip(lower=0.0)

    anchor_orders["estimated_lead_days"] = (
        (anchor_orders["order_estimated_delivery_date"] - anchor_orders["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)
    anchor_orders["carrier_to_cust_days"] = (
        (anchor_orders["order_delivered_customer_date"] - anchor_orders["order_delivered_carrier_date"]).dt.total_seconds() / 86400.0
    ).clip(lower=0.0)

    anchor_feats = anchor_orders[
        [
            "customer_unique_id",
            "approval_delay_hours",
            "carrier_handoff_days",
            "delivery_time_days",
            "estimated_vs_actual_days",
            "is_late_delivery",
            "late_days_positive",
            "estimated_lead_days",
            "carrier_to_cust_days",
        ]
    ].drop_duplicates(subset=["customer_unique_id"])

    # 3. Items + Products + Sellers + Geolocation features (orders <= t_obs).
    raw_items = pd.read_csv(raw_dir / "olist_order_items_dataset.csv")
    items = raw_items[raw_items["order_id"].isin(obs_order_ids)].copy()

    products = pd.read_csv(raw_dir / "olist_products_dataset.csv")
    cat_trans = pd.read_csv(raw_dir / "product_category_name_translation.csv")
    products = products.merge(cat_trans, on="product_category_name", how="left")
    products["category_en"] = (
        products["product_category_name_english"]
        .fillna(products["product_category_name"])
        .fillna("unknown")
    )
    products["product_volume_cm3"] = (
        products["product_length_cm"] * products["product_height_cm"] * products["product_width_cm"]
    )

    sellers = pd.read_csv(
        raw_dir / "olist_sellers_dataset.csv",
        usecols=["seller_id", "seller_zip_code_prefix", "seller_state"],
    )
    zip_centroids = build_zip_centroids(raw_dir)
    sellers_geo = sellers.merge(
        zip_centroids.rename(columns={"zip_prefix": "seller_zip_code_prefix", "lat": "seller_lat", "lng": "seller_lng"}),
        on="seller_zip_code_prefix",
        how="left",
    )

    items_enriched = (
        items.merge(
            orders_obs[["order_id", "customer_unique_id", "customer_zip_code_prefix", "customer_state"]],
            on="order_id",
            how="inner",
        )
        .merge(
            products[
                [
                    "product_id",
                    "category_en",
                    "product_weight_g",
                    "product_volume_cm3",
                    "product_photos_qty",
                    "product_description_lenght",
                ]
            ],
            on="product_id",
            how="left",
        )
        .merge(sellers_geo, on="seller_id", how="left")
        .merge(
            zip_centroids.rename(columns={"zip_prefix": "customer_zip_code_prefix", "lat": "cust_lat", "lng": "cust_lng"}),
            on="customer_zip_code_prefix",
            how="left",
        )
    )
    items_enriched["same_state_seller"] = (
        items_enriched["customer_state"] == items_enriched["seller_state"]
    ).astype(int)
    items_enriched["cust_seller_dist_km"] = haversine_km(
        items_enriched["cust_lat"],
        items_enriched["cust_lng"],
        items_enriched["seller_lat"],
        items_enriched["seller_lng"],
    )

    items_agg = (
        items_enriched.groupby("customer_unique_id", as_index=False)
        .agg(
            total_items=("order_item_id", "count"),
            total_item_price=("price", "sum"),
            total_freight=("freight_value", "sum"),
            mean_item_price=("price", "mean"),
            unique_products=("product_id", "nunique"),
            unique_categories=("category_en", "nunique"),
            unique_sellers=("seller_id", "nunique"),
            mean_product_weight_g=("product_weight_g", "mean"),
            mean_product_volume_cm3=("product_volume_cm3", "mean"),
            mean_product_photos_qty=("product_photos_qty", "mean"),
            mean_product_desc_len=("product_description_lenght", "mean"),
            same_state_seller=("same_state_seller", "max"),
            mean_cust_seller_dist_km=("cust_seller_dist_km", "mean"),
        )
    )
    items_agg["total_spend"] = items_agg["total_item_price"] + items_agg["total_freight"]
    items_agg["freight_ratio"] = items_agg["total_freight"] / (items_agg["total_item_price"] + 1e-6)
    items_agg["is_multi_item"] = (items_agg["total_items"] > 1).astype(int)
    items_agg["is_multi_seller"] = (items_agg["unique_sellers"] > 1).astype(int)
    items_agg["product_density"] = items_agg["mean_product_weight_g"] / (items_agg["mean_product_volume_cm3"] + 1.0)

    # Top product category by spend per customer (deterministic tie-break).
    top_cat = (
        items_enriched.groupby(["customer_unique_id", "category_en"], as_index=False)["price"]
        .sum()
        .sort_values(["customer_unique_id", "price", "category_en"], ascending=[True, False, True])
        .drop_duplicates(subset=["customer_unique_id"])
        .rename(columns={"category_en": "top_category_en"})[["customer_unique_id", "top_category_en"]]
    )

    # Primary seller and product on anchor order + strictly causal seller cumulative volume.
    anchor_item = (
        items.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates("order_id")[["order_id", "seller_id", "product_id"]]
        .rename(columns={"order_id": "anchor_order_id", "seller_id": "primary_seller_id", "product_id": "top_product_id"})
        .merge(
            sellers.rename(columns={"seller_id": "primary_seller_id", "seller_state": "primary_seller_state"}),
            on="primary_seller_id",
            how="left",
        )
    )
    ord_seller_seq = (
        orders[["order_id", "order_purchase_timestamp"]]
        .merge(raw_items[["order_id", "seller_id"]].drop_duplicates(), on="order_id", how="inner")
        .sort_values(["order_purchase_timestamp", "order_id"])
    )
    ord_seller_seq["seller_cum_orders"] = ord_seller_seq.groupby("seller_id").cumcount() + 1
    anchor_item = anchor_item.merge(
        ord_seller_seq[["order_id", "seller_id", "seller_cum_orders"]].rename(
            columns={"order_id": "anchor_order_id", "seller_id": "primary_seller_id"}
        ),
        on=["anchor_order_id", "primary_seller_id"],
        how="left",
    )

    # 4. Payments features (orders <= t_obs).
    payments = pd.read_csv(raw_dir / "olist_order_payments_dataset.csv")
    payments_obs = payments.merge(
        orders_obs[["order_id", "customer_unique_id"]],
        on="order_id",
        how="inner",
    )
    payments_obs["is_credit_card"] = (payments_obs["payment_type"] == "credit_card").astype(int)
    payments_obs["is_boleto"] = (payments_obs["payment_type"] == "boleto").astype(int)
    payments_obs["is_voucher"] = (payments_obs["payment_type"] == "voucher").astype(int)
    payments_obs["is_debit_card"] = (payments_obs["payment_type"] == "debit_card").astype(int)
    payments_obs["voucher_val"] = np.where(payments_obs["is_voucher"] == 1, payments_obs["payment_value"], 0.0)

    pay_agg = (
        payments_obs.groupby("customer_unique_id", as_index=False)
        .agg(
            total_payment_value=("payment_value", "sum"),
            max_installments=("payment_installments", "max"),
            mean_installments=("payment_installments", "mean"),
            payment_records_count=("payment_sequential", "count"),
            used_credit_card=("is_credit_card", "max"),
            used_boleto=("is_boleto", "max"),
            used_voucher=("is_voucher", "max"),
            used_debit_card=("is_debit_card", "max"),
            voucher_value=("voucher_val", "sum"),
        )
    )
    pay_agg["voucher_share"] = pay_agg["voucher_value"] / (pay_agg["total_payment_value"] + 1e-6)
    pay_agg["payment_per_installment"] = pay_agg["total_payment_value"] / pay_agg["max_installments"].clip(lower=1)
    primary_pay = (
        payments_obs.groupby(["customer_unique_id", "payment_type"], as_index=False)["payment_value"]
        .sum()
        .sort_values(["customer_unique_id", "payment_value", "payment_type"], ascending=[True, False, True])
        .drop_duplicates(subset=["customer_unique_id"])
        .rename(columns={"payment_type": "primary_payment_type"})[["customer_unique_id", "primary_payment_type"]]
    )

    # 5. Reviews features — STRICTLY filtered to review_answer_timestamp <= t_obs.
    reviews = pd.read_csv(
        raw_dir / "olist_order_reviews_dataset.csv",
        parse_dates=["review_creation_date", "review_answer_timestamp"],
    )
    reviews_obs = reviews.merge(
        orders_obs[["order_id", "customer_unique_id", "t_obs", "first_delivered_ts"]],
        on="order_id",
        how="inner",
    )
    reviews_obs = reviews_obs[reviews_obs["review_answer_timestamp"] <= reviews_obs["t_obs"]].copy()
    reviews_obs["has_comment"] = (
        reviews_obs["review_comment_title"].notna() | reviews_obs["review_comment_message"].notna()
    ).astype(int)
    reviews_obs["rev_comment_chars"] = (
        reviews_obs["review_comment_title"].fillna("").str.len()
        + reviews_obs["review_comment_message"].fillna("").str.len()
    )
    reviews_obs["review_response_delay_days"] = (
        (reviews_obs["review_answer_timestamp"] - reviews_obs["first_delivered_ts"]).dt.total_seconds() / 86400.0
    )

    rev_agg = (
        reviews_obs.groupby("customer_unique_id", as_index=False)
        .agg(
            reviews_count_by_obs=("review_id", "nunique"),
            mean_review_score=("review_score", "mean"),
            min_review_score=("review_score", "min"),
            has_review_comment=("has_comment", "max"),
            rev_comment_chars=("rev_comment_chars", "max"),
            review_response_delay_days=("review_response_delay_days", "mean"),
        )
    )
    rev_agg["has_review_by_obs"] = 1
    rev_agg["has_low_review"] = (rev_agg["min_review_score"] <= 2).astype(int)
    rev_agg["is_5star_review"] = (rev_agg["min_review_score"] == 5).astype(int)
    rev_agg["is_1star_review"] = (rev_agg["min_review_score"] == 1).astype(int)

    # 6. Assemble customer feature table aligned to cohort.
    features = (
        cohort.merge(order_agg, on="customer_unique_id", how="left")
        .merge(anchor_feats, on="customer_unique_id", how="left")
        .merge(items_agg, on="customer_unique_id", how="left")
        .merge(top_cat, on="customer_unique_id", how="left")
        .merge(anchor_item, on="anchor_order_id", how="left")
        .merge(pay_agg, on="customer_unique_id", how="left")
        .merge(primary_pay, on="customer_unique_id", how="left")
        .merge(rev_agg, on="customer_unique_id", how="left")
    )

    # Temporal / calendar features available at t_obs.
    features["recency_at_obs_days"] = (
        (features["t_obs"] - features["last_purchase_ts_obs"]).dt.total_seconds() / 86400.0
    )
    features["mean_order_value"] = features["total_spend"] / features["obs_total_orders"].clip(lower=1)
    features["purchase_hour"] = features["first_purchase_ts"].dt.hour
    features["purchase_dayofweek"] = features["first_purchase_ts"].dt.day_of_week
    features["purchase_is_weekend"] = features["purchase_dayofweek"].isin([5, 6]).astype(int)
    features["purchase_month"] = features["first_purchase_ts"].dt.month

    # Geography flags & prefix buckets.
    features["is_sp_state"] = (features["customer_state"] == "SP").astype(int)
    features["is_southeast"] = features["customer_state"].isin(SOUTHEAST_STATES).astype(int)
    features["zip1"] = "z1_" + (features["customer_zip_code_prefix"] // 10000).astype(str)
    features["zip2"] = "z2_" + (features["customer_zip_code_prefix"] // 1000).astype(str)
    features["customer_city_clean"] = features["customer_city"].fillna("unknown").astype(str)

    # Safe defaults for left-joined indicator/count columns.
    zero_fill_cols = [
        "reviews_count_by_obs",
        "has_review_by_obs",
        "has_low_review",
        "has_review_comment",
        "rev_comment_chars",
        "is_5star_review",
        "is_1star_review",
        "voucher_value",
        "voucher_share",
    ]
    for col in zero_fill_cols:
        features[col] = features[col].fillna(0)
        if col not in ("voucher_value", "voucher_share"):
            features[col] = features[col].astype(int)

    for cat_col in ("top_category_en", "primary_payment_type", "primary_seller_id", "primary_seller_state", "top_product_id"):
        features[cat_col] = features[cat_col].fillna("unknown")

    # Drop helper timestamp not meant as a model feature.
    features = features.drop(columns=["last_purchase_ts_obs"])

    assert len(features) == len(cohort), "Feature row count mismatch with cohort!"
    assert features["customer_unique_id"].is_unique, "Duplicate customer_unique_id in features!"
    assert (features["recency_at_obs_days"] >= 0).all(), "Negative recency_at_obs_days indicates leakage!"

    return features


def save_customer_features(raw_dir: Path, cohort_path: Path, out_path: Path) -> pd.DataFrame:
    """Build, validate, and save the modeling feature table."""
    df = build_customer_features(raw_dir=raw_dir, cohort_path=cohort_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df
