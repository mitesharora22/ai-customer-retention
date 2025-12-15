# 🧠 AI Customer Retention System

A **AI system** designed to predict customer churn, estimate long-term retention using survival analysis, explain predictions with interpretable AI techniques, and recommend targeted retention offers. The system is exposed through a **FastAPI-based inference service** and reflects real-world retention architectures..
---

## 🚀 Key Features

### Short-Term Churn Prediction  
- XGBoost-based classification model to estimate near-term churn risk.

### Long-Term Retention Modeling  
- Cox Proportional Hazards survival model to estimate customer lifetime and long-term churn risk.

### Explainable AI  
- SHAP-based explanations converted into business-friendly insights for transparency and trust.

### Offer Recommendation Engine  
- Rule-based retention logic to prevent over-discounting and revenue leakage.

### FastAPI Inference Service  
- Low-latency, production-ready REST APIs for prediction, explanation, and offer generation.

### No Data Leakage  
- Strict separation of training, inference, and decision layers to ensure model integrity.
---

## 🏗️ System Architecture
Raw Orders Data
↓
Feature Engineering
↓
Short-Term Churn Model (XGBoost)
↓
Long-Term Survival Model (Cox PH)
↓
Explainability (SHAP)
↓
Decision Logic
↓
Offer Engine
↓
FastAPI Endpoints
---

## 📂 Project Structure

ai_customer_retention/
│
├── data/
│ └── raw/
│ ├── orders.csv
│ ├── order_products__prior.csv
│ ├── products.csv
│ ├── aisles.csv
│ └── departments.csv
│
├── src/
│ ├── app.py # FastAPI inference service
│ ├── data_ingestion.py # Data loading and preparation
│ ├── feature_engineering.py # Customer-level feature creation
│ ├── churn_labeling.py # Churn labeling logic
│ ├── train_model.py # Short-term churn model training
│ ├── survival_model.py # Survival analysis model
│ ├── explainability.py # SHAP-based explanations
│ └── offer_engine.py # Retention offer logic
│
├── models/
│ ├── short_term_model.joblib
│ ├── short_term_metadata.json
│ └── survival_model.joblib
│
├── requirements.txt
└── README.md
---

## 📊 Dataset

- **Source:** Instacart Online Grocery Basket Analysis (Kaggle)  
- **Includes:**  
  - Order history  
  - Product information  
  - Reorder behavior  
  - Time between purchases  

The dataset is used to simulate **quick-commerce customer behavior**.
---

## 🧠 Modeling Approach

### Short-Term Churn Model
- Algorithm: **XGBoost**
- Objective: Predict near-term churn risk
- Metrics: ROC-AUC, PR-AUC
- Robust handling of class imbalance

### Survival Model
- Algorithm: **Cox Proportional Hazards**
- Objective: Estimate *when* churn is likely to occur
- Regularized to handle multicollinearity
- Outputs survival probabilities over time

### Explainability
- SHAP TreeExplainer (cached for performance)
- Identifies key behavioral drivers behind churn risk

**Example Output**
- short_term_risk ≈ 0.55
- long_term_risk ≈ 0.01
- Top Drivers:
       - Infrequent ordering
       - Reduced basket size
       - Declining repeat purchases
---

## 🏆 Why This Project Matters
- Mirrors real-world industry architectures
- Combines predictive modeling with survival analysis
- Fully explainable and auditable decisions
- Cost-efficient and scalable
---