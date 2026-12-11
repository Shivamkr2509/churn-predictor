"""Unit and temporal-leakage invariant tests for the Olist churn pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd

from src.features import build_customer_features
from src.modeling import (
    CategoryPriceRatioTransformer,
    bootstrap_churn_metrics,
    build_rfm_logreg_baseline,
    evaluate_churn_predictions,
)
from src.predict import score_customers
from src.targets import SplitConfig, build_churn_cohort, save_churn_cohort, validate_cohort_splits
from src.train import train_and_evaluate


def _write_synthetic_olist_raw(raw_dir: Path) -> None:
    """Create a minimal synthetic 9-table Olist dataset covering train/val/test and leakage cases."""
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Customers: 3 unique customers (A has 2 orders across time -> retained, B has 1 order -> churned, C has 1 order -> churned)
    customers = pd.DataFrame(
        [
            {"customer_id": "c_a1", "customer_unique_id": "u_a", "customer_zip_code_prefix": 1000, "customer_city": "sao paulo", "customer_state": "SP"},
            {"customer_id": "c_a2", "customer_unique_id": "u_a", "customer_zip_code_prefix": 1000, "customer_city": "sao paulo", "customer_state": "SP"},
            {"customer_id": "c_b1", "customer_unique_id": "u_b", "customer_zip_code_prefix": 20000, "customer_city": "rio de janeiro", "customer_state": "RJ"},
            {"customer_id": "c_c1", "customer_unique_id": "u_c", "customer_zip_code_prefix": 30000, "customer_city": "belo horizonte", "customer_state": "MG"},
        ]
    )
    customers.to_csv(raw_dir / "olist_customers_dataset.csv", index=False)

    # Orders:
    # u_a: train order delivered 2017-05-10 -> t_obs = 2017-05-17; repeat order on 2017-07-01 (in 180d horizon!)
    # u_b: val order delivered 2017-10-10 -> t_obs = 2017-10-17; review answered AFTER t_obs (2017-10-25)
    # u_c: test order delivered 2018-01-10 -> t_obs = 2018-01-17; review answered BEFORE t_obs (2018-01-12)
    orders = pd.DataFrame(
        [
            {
                "order_id": "o_a1", "customer_id": "c_a1", "order_status": "delivered",
                "order_purchase_timestamp": "2017-05-01 10:00:00",
                "order_approved_at": "2017-05-01 11:00:00",
                "order_delivered_carrier_date": "2017-05-03 10:00:00",
                "order_delivered_customer_date": "2017-05-10 10:00:00",
                "order_estimated_delivery_date": "2017-05-15 00:00:00",
            },
            {
                "order_id": "o_a2", "customer_id": "c_a2", "order_status": "delivered",
                "order_purchase_timestamp": "2017-07-01 10:00:00",
                "order_approved_at": "2017-07-01 11:00:00",
                "order_delivered_carrier_date": "2017-07-03 10:00:00",
                "order_delivered_customer_date": "2017-07-10 10:00:00",
                "order_estimated_delivery_date": "2017-07-15 00:00:00",
            },
            {
                "order_id": "o_b1", "customer_id": "c_b1", "order_status": "delivered",
                "order_purchase_timestamp": "2017-10-01 10:00:00",
                "order_approved_at": "2017-10-01 11:00:00",
                "order_delivered_carrier_date": "2017-10-03 10:00:00",
                "order_delivered_customer_date": "2017-10-10 10:00:00",
                "order_estimated_delivery_date": "2017-10-08 00:00:00",
            },
            {
                "order_id": "o_c1", "customer_id": "c_c1", "order_status": "delivered",
                "order_purchase_timestamp": "2018-01-01 10:00:00",
                "order_approved_at": "2018-01-01 11:00:00",
                "order_delivered_carrier_date": "2018-01-03 10:00:00",
                "order_delivered_customer_date": "2018-01-10 10:00:00",
                "order_estimated_delivery_date": "2018-01-20 00:00:00",
            },
        ]
    )
    orders.to_csv(raw_dir / "olist_orders_dataset.csv", index=False)

    items = pd.DataFrame(
        [
            {"order_id": "o_a1", "order_item_id": 1, "product_id": "p1", "seller_id": "s1", "shipping_limit_date": "2017-05-05", "price": 100.0, "freight_value": 15.0},
            {"order_id": "o_a2", "order_item_id": 1, "product_id": "p1", "seller_id": "s1", "shipping_limit_date": "2017-07-05", "price": 999.0, "freight_value": 50.0},
            {"order_id": "o_b1", "order_item_id": 1, "product_id": "p2", "seller_id": "s1", "shipping_limit_date": "2017-10-05", "price": 200.0, "freight_value": 20.0},
            {"order_id": "o_c1", "order_item_id": 1, "product_id": "p1", "seller_id": "s2", "shipping_limit_date": "2018-01-05", "price": 150.0, "freight_value": 10.0},
        ]
    )
    items.to_csv(raw_dir / "olist_order_items_dataset.csv", index=False)

    payments = pd.DataFrame(
        [
            {"order_id": "o_a1", "payment_sequential": 1, "payment_type": "credit_card", "payment_installments": 2, "payment_value": 115.0},
            {"order_id": "o_a2", "payment_sequential": 1, "payment_type": "voucher", "payment_installments": 1, "payment_value": 1049.0},
            {"order_id": "o_b1", "payment_sequential": 1, "payment_type": "boleto", "payment_installments": 1, "payment_value": 220.0},
            {"order_id": "o_c1", "payment_sequential": 1, "payment_type": "credit_card", "payment_installments": 3, "payment_value": 160.0},
        ]
    )
    payments.to_csv(raw_dir / "olist_order_payments_dataset.csv", index=False)

    reviews = pd.DataFrame(
        [
            {
                "review_id": "r_a1", "order_id": "o_a1", "review_score": 4,
                "review_comment_title": None, "review_comment_message": "ok",
                "review_creation_date": "2017-05-11 00:00:00", "review_answer_timestamp": "2017-05-12 00:00:00",
            },
            {
                "review_id": "r_a2", "order_id": "o_a2", "review_score": 1,
                "review_comment_title": "bad", "review_comment_message": "future review",
                "review_creation_date": "2017-07-11 00:00:00", "review_answer_timestamp": "2017-07-12 00:00:00",
            },
            {
                "review_id": "r_b1", "order_id": "o_b1", "review_score": 2,
                "review_comment_title": None, "review_comment_message": "late answer",
                "review_creation_date": "2017-10-11 00:00:00", "review_answer_timestamp": "2017-10-25 00:00:00",
            },
            {
                "review_id": "r_c1", "order_id": "o_c1", "review_score": 5,
                "review_comment_title": "great", "review_comment_message": "fast",
                "review_creation_date": "2018-01-11 00:00:00", "review_answer_timestamp": "2018-01-12 00:00:00",
            },
        ]
    )
    reviews.to_csv(raw_dir / "olist_order_reviews_dataset.csv", index=False)

    products = pd.DataFrame(
        [
            {"product_id": "p1", "product_category_name": "esporte_lazer", "product_name_lenght": 20, "product_description_lenght": 100, "product_photos_qty": 2, "product_weight_g": 500, "product_length_cm": 10, "product_height_cm": 10, "product_width_cm": 10},
            {"product_id": "p2", "product_category_name": "pc_gamer", "product_name_lenght": 15, "product_description_lenght": 80, "product_photos_qty": 1, "product_weight_g": 1000, "product_length_cm": 20, "product_height_cm": 10, "product_width_cm": 10},
        ]
    )
    products.to_csv(raw_dir / "olist_products_dataset.csv", index=False)

    sellers = pd.DataFrame(
        [
            {"seller_id": "s1", "seller_zip_code_prefix": 1000, "seller_city": "sao paulo", "seller_state": "SP"},
            {"seller_id": "s2", "seller_zip_code_prefix": 30000, "seller_city": "belo horizonte", "seller_state": "MG"},
        ]
    )
    sellers.to_csv(raw_dir / "olist_sellers_dataset.csv", index=False)

    pd.DataFrame(
        [{"product_category_name": "esporte_lazer", "product_category_name_english": "sports_leisure"}]
    ).to_csv(raw_dir / "product_category_name_translation.csv", index=False)

    # Deliberately include duplicate zip entries to test geolocation deduplication
    geo = pd.DataFrame(
        [
            {"geolocation_zip_code_prefix": 1000, "geolocation_lat": -23.55, "geolocation_lng": -46.63, "geolocation_city": "sao paulo", "geolocation_state": "SP"},
            {"geolocation_zip_code_prefix": 1000, "geolocation_lat": -23.55, "geolocation_lng": -46.63, "geolocation_city": "sao paulo", "geolocation_state": "SP"},
            {"geolocation_zip_code_prefix": 20000, "geolocation_lat": -22.90, "geolocation_lng": -43.17, "geolocation_city": "rio de janeiro", "geolocation_state": "RJ"},
            {"geolocation_zip_code_prefix": 30000, "geolocation_lat": -19.92, "geolocation_lng": -43.94, "geolocation_city": "belo horizonte", "geolocation_state": "MG"},
        ]
    )
    geo.to_csv(raw_dir / "olist_geolocation_dataset.csv", index=False)


class TestChurnPipelineInvariants(unittest.TestCase):
    def test_zero_future_leakage_and_geo_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            cohort_path = tmp_path / "cohort.csv"
            _write_synthetic_olist_raw(raw_dir)

            cohort = save_churn_cohort(raw_dir=raw_dir, out_path=cohort_path, config=SplitConfig())
            self.assertEqual(len(cohort), 3)
            self.assertEqual(set(cohort["split"]), {"train", "val", "test"})

            feats = build_customer_features(raw_dir=raw_dir, cohort_path=cohort_path).set_index("customer_unique_id")
            self.assertEqual(len(feats), 3)

            # u_a placed a future repeat order o_a2 (price=999) after t_obs -> must be retained=1,
            # but features must reflect ONLY o_a1 (price=100, count=1, review_score=4).
            row_a = feats.loc["u_a"]
            self.assertEqual(int(row_a["retained"]), 1)
            self.assertEqual(int(row_a["churned"]), 0)
            self.assertEqual(int(row_a["obs_total_orders"]), 1)
            self.assertAlmostEqual(float(row_a["total_item_price"]), 100.0)
            self.assertAlmostEqual(float(row_a["mean_review_score"]), 4.0)

            # u_b's review was answered AFTER t_obs -> must be invisible to features
            row_b = feats.loc["u_b"]
            self.assertEqual(int(row_b["has_review_by_obs"]), 0)
            self.assertTrue(pd.isna(row_b["mean_review_score"]))
            self.assertEqual(str(row_b["top_category_en"]), "pc_gamer")  # untranslated fallback
            self.assertEqual(int(row_b["is_late_delivery"]), 1)

            # u_c's review was answered BEFORE t_obs -> visible, and seller_cum_orders causal check
            row_c = feats.loc["u_c"]
            self.assertEqual(int(row_c["has_review_by_obs"]), 1)
            self.assertAlmostEqual(float(row_c["mean_review_score"]), 5.0)
            self.assertEqual(int(row_c["seller_cum_orders"]), 1)
            self.assertEqual(int(row_b["seller_cum_orders"]), 3)  # s1: o_a1, o_a2, o_b1

    def test_validate_cohort_splits_catches_temporal_overlap(self) -> None:
        bad = pd.DataFrame(
            {
                "customer_unique_id": ["u1", "u2", "u3"],
                "t_obs": pd.to_datetime(["2017-10-05", "2017-10-01", "2018-01-05"]),
                "split": ["train", "val", "test"],
            }
        )
        with self.assertRaises(AssertionError):
            validate_cohort_splits(bad)

    def test_category_price_ratio_uses_train_medians_only(self) -> None:
        train_x = pd.DataFrame({"top_category_en": ["a", "a", "b"], "mean_item_price": [10.0, 30.0, 100.0]})
        test_x = pd.DataFrame({"top_category_en": ["a", "c"], "mean_item_price": [40.0, 60.0]})
        tx = CategoryPriceRatioTransformer().fit(train_x)
        out = tx.transform(test_x)
        # Train median for 'a' is 20.0; global train median is 30.0 (used for unseen 'c').
        self.assertAlmostEqual(float(out.loc[0, "price_vs_cat_med"]), 40.0 / 20.0)
        self.assertAlmostEqual(float(out.loc[1, "price_vs_cat_med"]), 60.0 / 30.0)

    def test_evaluate_churn_predictions_lift_and_bounds(self) -> None:
        y_true = np.array([1] * 9 + [0])  # 10% retained (index 9)
        p_churn = np.array([0.99] * 9 + [0.10])  # retained customer ranked #1
        metrics = evaluate_churn_predictions(y_true, p_churn, top_frac=0.10)
        self.assertAlmostEqual(metrics["roc_auc"], 1.0)
        self.assertAlmostEqual(metrics["recall_retained_at_10pct"], 1.0)
        self.assertAlmostEqual(metrics["lift_retained_at_10pct"], 10.0)

    def test_train_refit_train_val_and_predict_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            features_path = tmp_path / "features.csv"
            out_dir = tmp_path / "out"
            rng = np.random.RandomState(42)

            rows = []
            for sp, n, n_ret in [("train", 60, 12), ("val", 40, 8), ("test", 30, 6)]:
                for i in range(n):
                    ret = 1 if i < n_ret else 0
                    rows.append(
                        {
                            "customer_unique_id": f"{sp}_{i}",
                            "anchor_order_id": f"ord_{sp}_{i}",
                            "first_purchase_ts": "2017-05-01",
                            "first_delivered_ts": "2017-05-10",
                            "t_obs": "2017-05-17" if sp == "train" else ("2017-10-17" if sp == "val" else "2018-01-17"),
                            "horizon_end": "2017-11-13",
                            "customer_zip_code_prefix": 1000,
                            "seller_zip_code_prefix": 1000,
                            "customer_city": "sao paulo",
                            "split": sp,
                            "retained": ret,
                            "churned": 1 - ret,
                            "mean_item_price": float(50 + rng.randint(0, 100)),
                            "total_freight": float(10 + rng.randint(0, 20)),
                            "seller_cum_orders": int(1 + rng.randint(0, 10)),
                            "customer_state": "SP",
                            "top_category_en": "sports_leisure",
                            "primary_payment_type": "credit_card",
                            "primary_seller_state": "SP",
                            "zip1": "z1_0",
                            "primary_seller_id": f"s_{i % 3}",
                            "top_product_id": f"p_{i % 4}",
                            "customer_city_clean": "sao paulo",
                            "zip2": "z2_1",
                            "purchase_month": 5,
                        }
                    )
            pd.DataFrame(rows).to_csv(features_path, index=False)

            metrics_df = train_and_evaluate(
                features_path=features_path,
                out_dir=out_dir,
                refit_train_val=True,
                cv_splits=2,
                n_jobs=1,
            )
            self.assertIn("test_after_train_val_refit", metrics_df.index)
            self.assertTrue((out_dir / "best_model.joblib").exists())
            self.assertTrue((out_dir / "production_model.joblib").exists())

            preds = score_customers(
                model_path=out_dir / "production_model.joblib",
                features_path=features_path,
                split="test",
            )
            self.assertEqual(len(preds), 30)
            self.assertEqual(int(preds["target_top_10pct"].sum()), 3)

    def test_bootstrap_churn_metrics_and_rfm_baseline(self) -> None:
        rng = np.random.default_rng(7)
        y_true = np.array([0] * 15 + [1] * 85, dtype=int)
        # Assign higher churn probability (lower retention propensity) to majority class y=1
        p_churn = np.concatenate([rng.uniform(0.60, 0.85, size=15), rng.uniform(0.75, 0.99, size=85)])
        ci_tbl = bootstrap_churn_metrics(y_true, p_churn, n_bootstrap=100, random_state=42)
        for metric_name, (pt, lo, hi) in ci_tbl.items():
            self.assertLessEqual(lo, pt, msg=f"{metric_name} lower CI > point")
            self.assertLessEqual(pt, hi, msg=f"{metric_name} point > upper CI")
            self.assertGreater(ci_tbl["lift_retained_at_10pct"][1], 1.0)

        X_rfm = pd.DataFrame(
            {
                "recency_at_obs_days": rng.uniform(7, 30, size=100),
                "obs_total_orders": np.concatenate([np.full(15, 2), np.ones(85)]),
                "total_spend": rng.uniform(30, 500, size=100),
                "ignored_col": rng.normal(size=100),
            }
        )
        rfm_pipe = build_rfm_logreg_baseline(max_iter=200).fit(X_rfm, y_true)
        probs = rfm_pipe.predict_proba(X_rfm)[:, 1]
        self.assertEqual(probs.shape, (100,))
        self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)))

    def test_saved_processed_cohort_if_present(self) -> None:
        cohort_path = Path("data/processed/customer_cohort_splits.csv")
        if not cohort_path.exists():
            self.skipTest("Processed cohort CSV not built in this environment.")
        cohort = pd.read_csv(cohort_path, parse_dates=["t_obs", "horizon_end"])
        validate_cohort_splits(cohort)
        self.assertTrue((cohort["horizon_end"] <= pd.Timestamp(SplitConfig().clean_data_end)).all())


if __name__ == "__main__":
    unittest.main()
