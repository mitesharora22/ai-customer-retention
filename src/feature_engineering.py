# src/feature_engineering.py

import pandas as pd
from .data_ingestion import create_base_table


def create_customer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-level data into customer-level features.
    Production-safe: separates long-term behavior from recency signals.
    """

    # -------------------------------------------------
    # Basket size per order
    # -------------------------------------------------
    basket_size = (
        df.groupby(["user_id", "order_id"])
        .size()
        .reset_index(name="basket_size")
    )

    # Merge basket size back
    df = df.merge(basket_size, on=["user_id", "order_id"], how="left")

    # -------------------------------------------------
    # Customer-level aggregations (HISTORICAL)
    # -------------------------------------------------
    customer_features = df.groupby("user_id").agg(
        avg_days_between_orders=("days_since_prior_order", "mean"),
        reorder_rate=("reordered", "mean"),
        avg_basket_size=("basket_size", "mean"),
        order_frequency=("order_id", "nunique"),
        last_order_number=("order_number", "max"),
    ).reset_index()

    # -------------------------------------------------
    # Recency proxy (USED ONLY FOR ANALYSIS, NOT TRAINING)
    # -------------------------------------------------
    customer_features["recency"] = (
        customer_features["avg_days_between_orders"]
        * customer_features["last_order_number"]
    )

    # -------------------------------------------------
    # ✅ LONG-TERM FREQUENCY (SAFE, NO LEAKAGE)
    # -------------------------------------------------
    customer_features["long_term_frequency"] = (
        customer_features["order_frequency"]
        / customer_features["last_order_number"]
    ).replace([float("inf"), -float("inf")], 0).fillna(0)

    # -------------------------------------------------
    # Optional: customer age proxy (useful for survival)
    # -------------------------------------------------
    customer_features["customer_age_orders"] = (
        customer_features["last_order_number"]
    )

    return customer_features



if __name__ == "__main__":
    base_df = create_base_table()
    customer_features = create_customer_features(base_df)

    print("Customer feature table created ✅")
    print(customer_features.head())
    print("Shape:", customer_features.shape)
