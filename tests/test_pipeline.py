import sys
sys.path.insert(0, "src")
import numpy as np
import pandas as pd
import pytest
from economics import plan_campaign
from survival import kaplan_meier


def test_kaplan_meier_no_events_means_everyone_survives():
    km = kaplan_meier([1, 2, 3, 4], [0, 0, 0, 0])
    assert (km["survival"] == 1.0).all()


def test_kaplan_meier_known_value():
    # 4 customers, one leaves at month 2 -> survival after month 2 = 1 - 1/3 = 2/3
    km = kaplan_meier([1, 2, 3, 4], [0, 1, 0, 0])
    assert km.loc[km.month == 2, "survival"].iloc[0] == pytest.approx(2 / 3)


def test_campaign_respects_budget_and_only_positive_value():
    active = pd.DataFrame({"monthly_charges": [100.0, 50.0, 10.0, 80.0]})
    proba = np.array([0.9, 0.5, 0.9, 0.1])
    targeted, s, _ = plan_campaign(active, proba, offer_cost=20, success_rate=0.5,
                                   horizon_months=12, budget=40)
    assert s["contacts"] <= 2                       # budget / cost
    assert (targeted["net_value"] > 0).all()
    assert s["spend"] <= 40


def test_api_predict_and_validation():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    assert c.get("/health").json() == {"status": "ok"}
    r = c.post("/predict", json={"tenure_months": 2, "monthly_charges": 95})
    assert r.status_code == 200 and 0 <= r.json()["churn_probability"] <= 1
    assert c.post("/predict", json={"tenure_months": -5, "monthly_charges": 95}).status_code == 422
    e = c.post("/explain", json={"tenure_months": 2, "monthly_charges": 95}).json()
    assert len(e["top_reasons"]) > 0


def test_high_risk_profile_scores_above_low_risk():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    hi = c.post("/predict", json={"tenure_months": 2, "monthly_charges": 100}).json()["churn_probability"]
    lo = c.post("/predict", json={"tenure_months": 60, "monthly_charges": 40, "contract": "Two year",
                                  "internet_service": "DSL", "tech_support": "Yes",
                                  "online_security": "Yes",
                                  "payment_method": "Credit card (automatic)"}).json()["churn_probability"]
    assert hi > lo
