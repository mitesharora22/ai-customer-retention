# src/survival_model.py

import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from lifelines import CoxPHFitter

from .data_ingestion import create_base_table
from .feature_engineering import create_customer_features


# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# -------------------------------------------------
# Prepare survival dataset (PRODUCTION SAFE)
# -------------------------------------------------
def prepare_survival_data(base_df, customer_features):
    """
    duration = customer lifetime in orders
    event = churn observed (proxy via long inactivity)
    """

    base_df = base_df.sort_values(["user_id", "order_number"])

    last_orders = (
        base_df.groupby("user_id")
        .agg(
            duration=("order_number", "max"),
            last_gap=("days_since_prior_order", "last")
        )
        .reset_index()
    )

    # Churn event: long inactivity (proxy)
    last_orders["event"] = (last_orders["last_gap"] >= 30).astype(int)

    survival_df = customer_features.merge(
        last_orders[["user_id", "duration", "event"]],
        on="user_id",
        how="inner"
    )

    # -----------------------------
    # SELECT STABLE SURVIVAL FEATURES
    # -----------------------------
    features = [
        "reorder_rate",
        "avg_basket_size"
    ]

    survival_df = survival_df[
        ["duration", "event"] + features
    ]

    # -----------------------------
    # Final safety cleaning
    # -----------------------------
    survival_df = survival_df.replace([np.inf, -np.inf], np.nan).dropna()

    return survival_df


# -------------------------------------------------
# Train survival model
# -------------------------------------------------
def train_survival_model():
    print("[INFO] Training survival model")

    base_df = create_base_table()
    customer_features = create_customer_features(base_df)

    survival_df = prepare_survival_data(base_df, customer_features)

    print("[INFO] Survival data shape:", survival_df.shape)
    print("[INFO] Event distribution:")
    print(survival_df["event"].value_counts(normalize=True))

    # -------------------------------------------------
    # Cox model with REGULARIZATION (CRITICAL)
    # -------------------------------------------------
    cph = CoxPHFitter(
        penalizer=0.1   # 🔑 prevents singular matrix
    )

    cph.fit(
        survival_df,
        duration_col="duration",
        event_col="event",
        show_progress=True
    )

    # Save model
    joblib.dump(cph, MODEL_DIR / "survival_model.joblib")

    print("[INFO] Survival model trained & saved ✅")
    cph.print_summary()


# -------------------------------------------------
# Main
# -------------------------------------------------
if __name__ == "__main__":
    train_survival_model()
