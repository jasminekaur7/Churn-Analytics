"""Kaplan-Meier survival curves written from scratch (no extra library).

Customers who are still active are 'censored': we know they lasted at least `tenure`
months but not when they will leave. Ignoring that biases churn analysis.
"""
import pandas as pd


def kaplan_meier(durations, events) -> pd.DataFrame:
    d = pd.DataFrame({"t": durations, "e": events})
    g = d.groupby("t").agg(events=("e", "sum"), exits=("e", "size")).sort_index()
    at_risk = g["exits"][::-1].cumsum()[::-1]          # customers still observed at time t
    g["survival"] = (1 - g["events"] / at_risk).cumprod()
    return g.reset_index().rename(columns={"t": "month"})[["month", "survival"]]


def km_by_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    out = []
    for name, part in df.groupby(group):
        km = kaplan_meier(part["tenure_months"], part["churned"])
        km[group] = name
        out.append(km)
    return pd.concat(out, ignore_index=True)


def retention_at(df: pd.DataFrame, group: str, month: int) -> pd.DataFrame:
    rows = []
    for name, part in df.groupby(group):
        km = kaplan_meier(part["tenure_months"], part["churned"])
        s = km.loc[km.month <= month, "survival"]
        rows.append({group: name, f"retained_at_{month}m": float(s.iloc[-1]) if len(s) else 1.0})
    return pd.DataFrame(rows)
