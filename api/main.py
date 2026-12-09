"""FastAPI service: serve churn predictions and explanations over HTTP.

Run:  uvicorn api.main:app --reload     then open http://127.0.0.1:8000/docs
"""
import sys
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bootstrap import ensure_artifacts  # noqa: E402
from explain import explain  # noqa: E402
from train_model import FEATURES  # noqa: E402

import os  # noqa: E402
os.chdir(ROOT)
ensure_artifacts()
model = joblib.load(ROOT / "models" / "churn_model.joblib")

app = FastAPI(title="Churn Decision API", version="1.0")


class Customer(BaseModel):
    tenure_months: int = Field(ge=0, le=100, examples=[6])
    monthly_charges: float = Field(gt=0, le=500, examples=[85.5])
    total_charges: float | None = Field(default=None, ge=0)
    senior_citizen: Literal[0, 1] = 0
    gender: Literal["Female", "Male"] = "Female"
    partner: Literal["Yes", "No"] = "No"
    dependents: Literal["Yes", "No"] = "No"
    phone_service: Literal["Yes", "No"] = "Yes"
    internet_service: Literal["DSL", "Fiber optic", "No"] = "Fiber optic"
    online_security: Literal["Yes", "No", "No internet service"] = "No"
    tech_support: Literal["Yes", "No", "No internet service"] = "No"
    contract: Literal["Month-to-month", "One year", "Two year"] = "Month-to-month"
    paperless_billing: Literal["Yes", "No"] = "Yes"
    payment_method: Literal["Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"] = "Electronic check"


def to_frame(c: Customer) -> pd.DataFrame:
    d = c.model_dump()
    if d["total_charges"] is None:
        d["total_charges"] = d["monthly_charges"] * d["tenure_months"]
    return pd.DataFrame([d])[FEATURES]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(c: Customer):
    p = float(model.predict_proba(to_frame(c))[0, 1])
    tier = "high" if p >= 0.5 else "medium" if p >= 0.25 else "low"
    return {"churn_probability": round(p, 4), "risk_tier": tier}


@app.post("/explain")
def explain_endpoint(c: Customer):
    frame = to_frame(c)
    p = float(model.predict_proba(frame)[0, 1])
    reasons = explain(model, frame, top=5).to_dict("records")
    return {"churn_probability": round(p, 4), "top_reasons": reasons}
