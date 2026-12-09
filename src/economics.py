"""Retention economics: turn churn probabilities into a money-optimal contact list.

Expected net value of contacting customer i
    EV_i = p_i * success_rate * (monthly_charges_i * horizon_months) - offer_cost
We only contact customers with EV > 0, best first, until the budget runs out.
"""
import pandas as pd


def plan_campaign(active: pd.DataFrame, proba, offer_cost: float, success_rate: float,
                  horizon_months: int, budget: float):
    d = active.copy()
    d["churn_risk"] = proba
    d["revenue_at_risk"] = d["monthly_charges"] * horizon_months
    d["expected_saved"] = d["churn_risk"] * success_rate * d["revenue_at_risk"]
    d["net_value"] = d["expected_saved"] - offer_cost
    d = d.sort_values("net_value", ascending=False)

    max_contacts = int(budget // offer_cost) if offer_cost > 0 else len(d)
    targeted = d[d["net_value"] > 0].head(max_contacts).copy()
    spend = offer_cost * len(targeted)
    saved = float(targeted["expected_saved"].sum())
    summary = {
        "contacts": len(targeted),
        "spend": spend,
        "expected_revenue_saved": saved,
        "net_value": saved - spend,
        "roi": (saved - spend) / spend if spend else 0.0,
    }
    # Curve: cumulative net value as we contact more people (shows the optimum)
    curve = d.reset_index(drop=True).assign(n=lambda x: x.index + 1)
    curve["cum_net_value"] = curve["net_value"].cumsum()
    return targeted, summary, curve[["n", "cum_net_value"]]
