# src/explainability.py

import joblib
import json
import shap
import pandas as pd
import numpy as np
from pathlib import Path

from .data_ingestion import create_base_table
from .feature_engineering import create_customer_features

# -------------------------------------------------
# Paths
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SHORT_TERM_MODEL_PATH = MODEL_DIR / "short_term_model.joblib"
SURVIVAL_MODEL_PATH = MODEL_DIR / "survival_model.joblib"
METADATA_PATH = MODEL_DIR / "short_term_metadata.json"

# -------------------------------------------------
# Feature definitions
# -------------------------------------------------
SURVIVAL_FEATURES = [
    "reorder_rate",
    "avg_basket_size"
]

# -------------------------------------------------
# Business-friendly feature mapping
# -------------------------------------------------
FEATURE_REASON_MAP = {
    "reorder_rate": "Customer is repeating purchases less frequently",
    "avg_basket_size": "Average basket size has reduced",
    "order_frequency": "Customer places orders infrequently",
    "long_term_frequency": "Long-term ordering habit is weakening"
}

# -------------------------------------------------
# GLOBAL CACHED OBJECTS (LOADED ONCE)
# -------------------------------------------------
SHORT_TERM_MODEL = None
SURVIVAL_MODEL = None
FEATURES = None
SHAP_EXPLAINER = None
CUSTOMER_FEATURES_DF = None


# -------------------------------------------------
# Load everything ONCE (FAST)
# -------------------------------------------------
def initialize_explainability():
    global SHORT_TERM_MODEL, SURVIVAL_MODEL
    global FEATURES, SHAP_EXPLAINER, CUSTOMER_FEATURES_DF

    if SHORT_TERM_MODEL is not None:
        return  # already initialized

    print("[INFO] Initializing explainability artifacts...")

    # Load models
    SHORT_TERM_MODEL = joblib.load(SHORT_TERM_MODEL_PATH)
    SURVIVAL_MODEL = joblib.load(SURVIVAL_MODEL_PATH)

    # Load feature list
    with open(METADATA_PATH, "r") as f:
        FEATURES = json.load(f)["features"]

    # Load data & compute customer features ONCE
    base_df = create_base_table()
    CUSTOMER_FEATURES_DF = create_customer_features(base_df)

    # Build SHAP explainer ONCE
    SHAP_EXPLAINER = shap.TreeExplainer(SHORT_TERM_MODEL)

    print("[INFO] Explainability ready ✅")


# -------------------------------------------------
# Explain one customer (FAST)
# -------------------------------------------------
def explain_customer(customer_id: int, horizon_orders: int = 30) -> dict:
    """
    Explain churn risk & decision for a single customer.
    Optimized for production inference.
    """

    # Ensure initialization
    initialize_explainability()

    # -------------------------
    # Fetch customer row
    # -------------------------
    row = CUSTOMER_FEATURES_DF[
        CUSTOMER_FEATURES_DF["user_id"] == customer_id
    ]

    if row.empty:
        raise ValueError(f"Customer {customer_id} not found")

    # -------------------------
    # Short-term churn risk
    # -------------------------
    X_short = row[FEATURES]
    short_term_risk = float(
        SHORT_TERM_MODEL.predict_proba(X_short)[0, 1]
    )

    # -------------------------
    # Long-term survival risk
    # -------------------------
    X_survival = row[SURVIVAL_FEATURES]
    survival_fn = SURVIVAL_MODEL.predict_survival_function(X_survival)
    survival_prob = survival_fn.iloc[:, -1].values[0]
    long_term_risk = float(1 - survival_prob)

    # -------------------------
    # SHAP explanation
    # -------------------------
    shap_values = SHAP_EXPLAINER.shap_values(X_short)[0]

    contributions = dict(zip(FEATURES, shap_values))

    top_features = sorted(
        contributions.items(),
        key=lambda x: abs(x[1]),
        reverse=True
    )[:3]

    reasons = [
        {
            "feature": feature,
            "impact": float(impact),
            "reason": FEATURE_REASON_MAP.get(
                feature,
                f"{feature} impacts churn risk"
            )
        }
        for feature, impact in top_features
    ]

    # -------------------------
    # Decision logic
    # -------------------------
    decision = (
        "Intervene"
        if short_term_risk > 0.7 and long_term_risk > 0.5
        else "No Action"
    )

    return {
        "user_id": int(customer_id),
        "short_term_risk": short_term_risk,
        "long_term_risk": long_term_risk,
        "decision": decision,
        "top_reasons": reasons
    }


# -------------------------------------------------
# Local test
# -------------------------------------------------
if __name__ == "__main__":
    explanation = explain_customer(customer_id=1)
    print(json.dumps(explanation, indent=4))
