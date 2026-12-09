"""Step 4 - Train an interpretable model, benchmark it against a stronger one, save artifacts.

Design choices (good to explain in interviews):
* Logistic Regression is the production model: its probabilities are well calibrated
  (needed for expected-value maths) and each prediction can be explained exactly.
* HistGradientBoosting is a challenger. If it only wins by a hair, simplicity wins.
* Business metric: lift - what share of churners sit in the top 20% of risk scores.
"""
import json
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "senior_citizen"]
CATEGORICAL = ["gender", "partner", "dependents", "phone_service", "internet_service",
               "online_security", "tech_support", "contract", "paperless_billing", "payment_method"]
FEATURES = NUMERIC + CATEGORICAL


def build(model):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", pre), ("model", model)])


def lift_at(y_true, proba, frac=0.2):
    """Share of all churners captured in the top `frac` of customers by risk."""
    k = int(len(y_true) * frac)
    top = np.argsort(-proba)[:k]
    return float(np.asarray(y_true)[top].sum() / np.asarray(y_true).sum())


def main():
    con = sqlite3.connect("data/churn.db")
    df = pd.read_sql_query("SELECT * FROM customer_360", con)
    con.close()
    X, y = df[FEATURES], df["churned"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "Logistic Regression": build(LogisticRegression(max_iter=1000)),
        "Gradient Boosting": build(HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                                  max_iter=200, random_state=42)),
    }
    results = {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        results[name] = {
            "roc_auc": round(roc_auc_score(y_te, p), 3),
            "pr_auc": round(average_precision_score(y_te, p), 3),
            "brier": round(brier_score_loss(y_te, p), 3),
            "top20_capture": round(lift_at(y_te, p, 0.2), 3),
        }
        print(name, results[name])

    prod = models["Logistic Regression"]
    names = [n.split("__", 1)[1] for n in prod.named_steps["prep"].get_feature_names_out()]
    coefs = prod.named_steps["model"].coef_[0]
    drivers = (pd.DataFrame({"feature": names, "coefficient": coefs})
               .assign(abs_c=lambda d: d.coefficient.abs()).sort_values("abs_c", ascending=False)
               .head(12).drop(columns="abs_c"))

    joblib.dump(prod, "models/churn_model.joblib")
    json.dump({"production_model": "Logistic Regression", "results": results,
               "train_rows": len(X_tr), "test_rows": len(X_te),
               "base_churn_rate": round(float(y.mean()), 4),
               "top_features": drivers.round(4).to_dict("records")},
              open("models/metrics.json", "w"), indent=2)
    print("\nTop drivers (coefficient > 0 raises churn risk):\n", drivers.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
