# src/churn_labeling.py

import pandas as pd
import numpy as np
from .data_ingestion import create_base_table
from .feature_engineering import create_customer_features



def label_churn(
    base_df: pd.DataFrame,
    customer_features: pd.DataFrame,
    observation_window_days: int = 30,
    min_orders_required: int = 2,
    soft_churn_threshold: float = 0.8
) -> pd.DataFrame:
    """
    Production-grade churn labeling using:
    - Personalized inactivity
    - Engagement decay
    - Soft churn scoring

    Includes safety guards to avoid single-class labels.
    """

    print("\n[INFO] Starting churn labeling...")

    # --------------------------------------------------
    # STEP 1: Compute last order gap per customer
    # --------------------------------------------------
    base_df = base_df.sort_values(["user_id", "order_number"])

    last_orders = (
        base_df.groupby("user_id")
        .agg(
            last_order_gap=("days_since_prior_order", "last"),
            total_orders=("order_id", "nunique")
        )
        .reset_index()
    )

    churn_df = customer_features.merge(
        last_orders,
        on="user_id",
        how="left"
    )

    # Handle missing / zero gaps
    churn_df["last_order_gap"] = (
        churn_df["last_order_gap"]
        .fillna(churn_df["avg_days_between_orders"])
        .clip(lower=1)
    )

    print("[DEBUG] Last order gap stats:")
    print(churn_df["last_order_gap"].describe())

    # --------------------------------------------------
    # STEP 2: Personalized inactivity signal
    # --------------------------------------------------
    churn_df["personalized_threshold"] = (
        churn_df["avg_days_between_orders"] * 2.5
    ).clip(lower=observation_window_days)

    churn_df["inactive_score"] = (
        churn_df["last_order_gap"] / churn_df["personalized_threshold"]
    ).clip(upper=3)

    churn_df["inactive_flag"] = (churn_df["inactive_score"] > 1).astype(int)

    print("\n[DEBUG] Inactivity flags distribution:")
    print(churn_df["inactive_flag"].value_counts(normalize=True))

    # --------------------------------------------------
    # STEP 3: Engagement decay signal
    # --------------------------------------------------
    churn_df["historical_order_rate"] = (
        churn_df["order_frequency"] / churn_df["last_order_number"]
    ).replace([np.inf, -np.inf], 0).fillna(0)

    churn_df["recent_order_rate"] = 1 / churn_df["last_order_gap"]

    churn_df["engagement_decay_score"] = (
        churn_df["recent_order_rate"]
        / (churn_df["historical_order_rate"] + 1e-6)
    ).clip(upper=2)

    churn_df["engagement_decay_flag"] = (
        churn_df["engagement_decay_score"] < 0.5
    ).astype(int)

    print("\n[DEBUG] Engagement decay flags distribution:")
    print(churn_df["engagement_decay_flag"].value_counts(normalize=True))

    # --------------------------------------------------
    # STEP 4: Soft churn score (continuous)
    # --------------------------------------------------
    churn_df["soft_churn_score"] = (
        0.6 * churn_df["inactive_score"]
        + 0.4 * (1 - churn_df["engagement_decay_score"])
    )

    print("\n[DEBUG] Soft churn score summary:")
    print(churn_df["soft_churn_score"].describe())

    # --------------------------------------------------
    # STEP 5: Final churn label (binary)
    # --------------------------------------------------
    churn_df["churn"] = (
        (churn_df["soft_churn_score"] > soft_churn_threshold) &
        (churn_df["total_orders"] >= min_orders_required)
    ).astype(int)

    print("\n[INFO] Final churn label distribution:")
    print(churn_df["churn"].value_counts())
    print(churn_df["churn"].value_counts(normalize=True))

    if churn_df["churn"].nunique() < 2:
        raise ValueError(
            "⚠️ Churn labeling resulted in a single class. "
            "Try lowering soft_churn_threshold or min_orders_required."
        )

    print("\n[INFO] Churn labeling completed successfully ✅")

    return churn_df


if __name__ == "__main__":
    base_df = create_base_table()
    customer_features = create_customer_features(base_df)

    churn_labeled_df = label_churn(base_df, customer_features)

    print("\n[INFO] Sample labeled data:")
    print(
        churn_labeled_df[
            ["user_id", "soft_churn_score", "total_orders", "churn"]
        ].head()
    )
