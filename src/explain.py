"""Exact per-customer explanations for a logistic-regression pipeline.

For a linear model, log-odds = intercept + sum(coef_j * x_j). Each term is that
feature's exact contribution, so no approximation (like SHAP sampling) is needed.
"""
import pandas as pd

PRETTY = {
    "tenure_months": "tenure", "monthly_charges": "monthly charges", "total_charges": "total charges",
    "senior_citizen": "senior citizen",
}


def _label(feature: str) -> str:
    if feature in PRETTY:
        return PRETTY[feature]
    col, _, val = feature.partition("_")
    return feature.replace("_", " = ", 1) if val else feature


def explain(pipe, row: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    x = prep.transform(row)
    x = x.toarray()[0] if hasattr(x, "toarray") else x[0]
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    df = pd.DataFrame({"feature": [_label(n) for n in names], "contribution": model.coef_[0] * x})
    df = df[df.contribution.abs() > 1e-9]
    df["direction"] = df.contribution.apply(lambda c: "raises risk" if c > 0 else "lowers risk")
    return df.reindex(df.contribution.abs().sort_values(ascending=False).index).head(top).round(3)
