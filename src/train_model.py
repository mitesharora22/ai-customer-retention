# src/train_model.py

import joblib
import json
import numpy as np
from pathlib import Path
from datetime import datetime

from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from .data_ingestion import create_base_table
from .feature_engineering import create_customer_features


# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


# -------------------------------------------------
# Short-term churn label (PRODUCTION LOGIC)
# -------------------------------------------------
def short_term_churn_label(df, min_days=14):
    """
    Personalized short-term churn definition:
    Customer is churned if last inactivity gap is
    significantly higher than their normal cadence.
    """
    threshold = np.maximum(
        min_days,
        2 * df["avg_days_between_orders"]
    )
    return (df["last_order_gap"] > threshold).astype(int)


# -------------------------------------------------
# Training
# -------------------------------------------------
def train_short_term_model():
    print("[INFO] Training short-term churn model")

    # ---------------------------------------------
    # Load raw & feature data
    # ---------------------------------------------
    base_df = create_base_table()
    customer_features = create_customer_features(base_df)

    # ---------------------------------------------
    # Compute last order gap (FUTURE-INACTIVITY PROXY)
    # ---------------------------------------------
    last_gap = (
        base_df.sort_values(["user_id", "order_number"])
        .groupby("user_id")
        .agg(last_order_gap=("days_since_prior_order", "last"))
        .reset_index()
    )

    customer_features = customer_features.merge(
        last_gap,
        on="user_id",
        how="left"
    )

    customer_features["last_order_gap"] = (
        customer_features["last_order_gap"]
        .fillna(customer_features["avg_days_between_orders"])
        .clip(lower=1)
    )

    # ---------------------------------------------
    # TIME-BASED SPLIT (OUT-OF-TIME)
    # ---------------------------------------------
    cutoff = customer_features["last_order_number"].quantile(0.75)

    train_df = customer_features[
        customer_features["last_order_number"] <= cutoff
    ].copy()

    test_df = customer_features[
        customer_features["last_order_number"] > cutoff
    ].copy()

    # ---------------------------------------------
    # Create SHORT-TERM churn labels
    # ---------------------------------------------
    y_train = short_term_churn_label(train_df)
    y_test = short_term_churn_label(test_df)

    print("\n[DEBUG] Train label distribution:")
    print(y_train.value_counts(normalize=True))
    print("[DEBUG] Test label distribution:")
    print(y_test.value_counts(normalize=True))

    if y_train.nunique() < 2:
        raise ValueError(
            "Training labels have only one class. "
            "Short-term churn definition needs adjustment."
        )

    # ---------------------------------------------
    # FEATURES (HISTORICAL ONLY — NO LEAKAGE)
    # ---------------------------------------------
    features = [
        "reorder_rate",
        "avg_basket_size",
        "order_frequency",
        "long_term_frequency"
    ]

    X_train = train_df[features]
    X_test = test_df[features]

    # ---------------------------------------------
    # Handle class imbalance
    # ---------------------------------------------
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()
    scale_pos_weight = neg / max(pos, 1)

    print(f"[INFO] scale_pos_weight: {scale_pos_weight:.2f}")

    # ---------------------------------------------
    # Model
    # ---------------------------------------------
    model = XGBClassifier(
        n_estimators=250,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )

    model.fit(X_train, y_train)

    # ---------------------------------------------
    # Evaluation
    # ---------------------------------------------
    preds = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)

    print(f"[INFO] Short-term ROC-AUC: {auc:.3f}")

    # ---------------------------------------------
    # Save artifacts
    # ---------------------------------------------
    joblib.dump(model, MODEL_DIR / "short_term_model.joblib")

    with open(MODEL_DIR / "short_term_metadata.json", "w") as f:
        json.dump(
            {
                "auc": auc,
                "timestamp": datetime.utcnow().isoformat(),
                "features": features,
                "label_definition": "last_order_gap > max(14, 2 × avg_days_between_orders)"
            },
            f,
            indent=4
        )

    print("[INFO] Short-term model saved ✅")


# -------------------------------------------------
# Main
# -------------------------------------------------
if __name__ == "__main__":
    train_short_term_model()
