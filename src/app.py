# src/app.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib
import json

# -------------------- RELATIVE IMPORTS --------------------
from .data_ingestion import create_base_table
from .feature_engineering import create_customer_features
from .explainability import explain_customer
from .offer_engine import generate_offer
import shap

explainer = None

# ---------------------------------------------------------
# App initialization
# ---------------------------------------------------------
app = FastAPI(
    title="AI Customer Retention System",
    description="Production-grade churn prediction with survival analysis, explainability, and offer engine",
    version="1.0.0"
)

# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

SHORT_TERM_MODEL_PATH = MODEL_DIR / "short_term_model.joblib"
SURVIVAL_MODEL_PATH = MODEL_DIR / "survival_model.joblib"
METADATA_PATH = MODEL_DIR / "short_term_metadata.json"

# ---------------------------------------------------------
# Global objects (loaded once)
# ---------------------------------------------------------
short_term_model = None
survival_model = None
features = None
customer_features_df = None

# ---------------------------------------------------------
# Startup event: load models & data once
# ---------------------------------------------------------
@app.on_event("startup")
def load_artifacts():
    global short_term_model, survival_model, features
    global customer_features_df, explainer

    short_term_model = joblib.load(SHORT_TERM_MODEL_PATH)
    survival_model = joblib.load(SURVIVAL_MODEL_PATH)

    with open(METADATA_PATH) as f:
        features = json.load(f)["features"]

    base_df = create_base_table()
    customer_features_df = create_customer_features(base_df)

    # 🔥 BUILD SHAP EXPLAINER ONCE
    explainer = shap.TreeExplainer(short_term_model)

    print("[INFO] Models + SHAP explainer loaded")

# ---------------------------------------------------------
# Response schemas
# ---------------------------------------------------------
class PredictionResponse(BaseModel):
    user_id: int
    short_term_risk: float
    long_term_risk: float
    decision: str

# ---------------------------------------------------------
# Health check
# ---------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok"}

# ---------------------------------------------------------
# Predict churn risk
# ---------------------------------------------------------
@app.get("/predict/{user_id}", response_model=PredictionResponse)
def predict(user_id: int):
    row = customer_features_df[
        customer_features_df["user_id"] == user_id
    ]

    if row.empty:
        raise HTTPException(status_code=404, detail="User not found")

    # -------- Short-term churn risk --------
    X_short = row[features]
    short_term_risk = float(
        short_term_model.predict_proba(X_short)[0, 1]
    )

    # -------- Long-term survival risk --------
    survival_features = [
        "reorder_rate",
        "avg_basket_size"
    ]

    X_survival = row[survival_features]
    survival_fn = survival_model.predict_survival_function(X_survival)
    survival_prob = survival_fn.iloc[:, -1].values[0]
    long_term_risk = float(1 - survival_prob)

    # -------- Decision logic --------
    decision = (
        "Intervene"
        if short_term_risk > 0.7 and long_term_risk > 0.5
        else "No Action"
    )

    return {
        "user_id": user_id,
        "short_term_risk": round(short_term_risk, 4),
        "long_term_risk": round(long_term_risk, 4),
        "decision": decision
    }

# ---------------------------------------------------------
# Explain prediction
# ---------------------------------------------------------
@app.get("/explain/{user_id}")
def explain(user_id: int):
    try:
        return explain_customer(user_id)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))

# ---------------------------------------------------------
# Generate offer
# ---------------------------------------------------------
@app.get("/offer/{user_id}")
def offer(user_id: int):
    prediction = predict(user_id)

    # Simple placeholder segmentation
    customer_segment = "MEDIUM_VALUE"

    offer = generate_offer(
        short_term_risk=prediction["short_term_risk"],
        long_term_risk=prediction["long_term_risk"],
        customer_segment=customer_segment,
        offers_received_last_30d=0
    )

    return {
        "user_id": user_id,
        "decision": prediction["decision"],
        "offer": offer
    }
