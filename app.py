"""Streamlit dashboard: churn analytics + retention decision engine."""
import json
import sqlite3
import sys

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, "src")
from bootstrap import ensure_artifacts  # noqa: E402
from economics import plan_campaign  # noqa: E402
from explain import explain  # noqa: E402
from segment import segment_customers  # noqa: E402
from survival import km_by_group, retention_at  # noqa: E402
from train_model import FEATURES  # noqa: E402

st.set_page_config(page_title="Retention Decision Engine", layout="wide")
ensure_artifacts()


@st.cache_data
def load_data():
    con = sqlite3.connect("data/churn.db")
    df = pd.read_sql_query("SELECT * FROM customer_360", con)
    con.close()
    df["tenure_bucket"] = pd.cut(df["tenure_months"], [0, 12, 24, 48, 72],
                                 labels=["0-12", "13-24", "25-48", "49+"])
    return df


@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")


df, model = load_data(), load_model()
metrics = json.load(open("models/metrics.json"))
df["churn_risk"] = model.predict_proba(df[FEATURES])[:, 1]

st.title("Retention Decision Engine")
st.caption("Who should we contact, and is it worth the money? SQL analytics + calibrated ML + "
           "survival analysis + segmentation. Data is simulated telecom data.")

tabs = st.tabs(["Overview", "Retention planner", "Survival", "Segments", "Model", "Predict & explain"])

# ---------------- Overview ----------------
with tabs[0]:
    sel = st.multiselect("Contract", sorted(df.contract.unique()), default=sorted(df.contract.unique()))
    f = df[df.contract.isin(sel)]
    if f.empty:
        st.warning("No customers match this filter.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Customers", f"{len(f):,}")
        c2.metric("Churn rate", f"{f.churned.mean():.1%}")
        c3.metric("Monthly revenue lost", f"${f.loc[f.churned == 1, 'monthly_charges'].sum():,.0f}")
        c4.metric("Avg tenure (months)", f"{f.tenure_months.mean():.1f}")
        a, b = st.columns(2)
        a.plotly_chart(px.bar(f.groupby("contract", as_index=False).churned.mean(), x="contract", y="churned",
                              title="Churn rate by contract").update_yaxes(tickformat=".0%"), width="stretch")
        b.plotly_chart(px.bar(f.groupby("tenure_bucket", as_index=False, observed=True).churned.mean(),
                              x="tenure_bucket", y="churned", title="Churn rate by tenure (months)"
                              ).update_yaxes(tickformat=".0%"), width="stretch")

# ---------------- Retention planner ----------------
with tabs[1]:
    st.subheader("Budget-constrained retention campaign")
    st.write("Expected value of contacting a customer = churn probability x offer success rate x "
             "revenue over the horizon - offer cost. We contact only customers with positive value, best first.")
    p1, p2, p3, p4 = st.columns(4)
    cost = p1.number_input("Offer cost per customer ($)", 1.0, 500.0, 40.0)
    succ = p2.slider("Offer success rate", 0.05, 0.9, 0.30)
    horizon = p3.slider("Revenue horizon (months)", 3, 36, 12)
    budget = p4.number_input("Campaign budget ($)", 100.0, 500000.0, 20000.0, step=500.0)

    active = df[df.churned == 0]
    targeted, s, curve = plan_campaign(active, active["churn_risk"], cost, succ, horizon, budget)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Customers to contact", f"{s['contacts']:,}")
    k2.metric("Spend", f"${s['spend']:,.0f}")
    k3.metric("Expected revenue saved", f"${s['expected_revenue_saved']:,.0f}")
    k4.metric("ROI", f"{s['roi']:.0%}")
    st.plotly_chart(px.line(curve, x="n", y="cum_net_value",
                            title="Cumulative net value vs customers contacted (peak = optimal list size)",
                            labels={"n": "Customers contacted", "cum_net_value": "Cumulative net value ($)"}),
                    width="stretch")
    st.dataframe(targeted[["customer_id", "contract", "tenure_months", "monthly_charges", "churn_risk",
                           "expected_saved", "net_value"]].head(50).round(2), width="stretch", hide_index=True)

# ---------------- Survival ----------------
with tabs[2]:
    st.subheader("Kaplan-Meier survival: how long do customers stay?")
    group = st.selectbox("Compare by", ["contract", "internet_service", "payment_method"])
    km = km_by_group(df, group)
    st.plotly_chart(px.line(km, x="month", y="survival", color=group, line_shape="hv",
                            title="Probability a customer is still active after N months",
                            ).update_yaxes(tickformat=".0%"), width="stretch")
    st.dataframe(retention_at(df, group, 24).round(3), hide_index=True)
    st.caption("Active customers are treated as censored, so this does not understate how long people stay.")

# ---------------- Segments ----------------
with tabs[3]:
    st.subheader("Customer segments (K-Means)")
    seg_map, profile = segment_customers(df)
    st.dataframe(profile, width="stretch", hide_index=True)
    merged = df.merge(seg_map, on="customer_id")
    st.plotly_chart(px.scatter(merged.sample(1500, random_state=1), x="tenure_months", y="monthly_charges",
                               color="segment", title="Segments by tenure and monthly charges", opacity=0.6),
                    width="stretch")

# ---------------- Model ----------------
with tabs[4]:
    st.subheader(f"Production model: {metrics['production_model']}")
    st.dataframe(pd.DataFrame(metrics["results"]).T, width="stretch")
    st.caption("top20_capture = share of all churners found in the riskiest 20% of customers "
               "(random would be 20%). Brier score: lower means better-calibrated probabilities.")
    drv = pd.DataFrame(metrics["top_features"]).sort_values("coefficient")
    st.plotly_chart(px.bar(drv, x="coefficient", y="feature", orientation="h",
                           title="Strongest drivers (positive raises churn risk)"), width="stretch")

# ---------------- Predict & explain ----------------
with tabs[5]:
    st.subheader("Score one customer and see why")
    x1, x2, x3 = st.columns(3)
    contract = x1.selectbox("Contract", sorted(df.contract.unique()))
    internet_s = x1.selectbox("Internet service", sorted(df.internet_service.unique()))
    tenure = x1.slider("Tenure (months)", 1, 72, 6)
    monthly = x2.slider("Monthly charges ($)", 18.0, 120.0, 85.0)
    payment = x2.selectbox("Payment method", sorted(df.payment_method.unique()))
    tech = x2.selectbox("Tech support", ["Yes", "No", "No internet service"], index=1)
    security = x3.selectbox("Online security", ["Yes", "No", "No internet service"], index=1)
    senior = x3.selectbox("Senior citizen", [0, 1])
    paperless = x3.selectbox("Paperless billing", ["Yes", "No"])
    row = pd.DataFrame([{
        "tenure_months": tenure, "monthly_charges": monthly, "total_charges": monthly * tenure,
        "senior_citizen": senior, "gender": "Female", "partner": "No", "dependents": "No",
        "phone_service": "Yes", "internet_service": internet_s, "online_security": security,
        "tech_support": tech, "contract": contract, "paperless_billing": paperless, "payment_method": payment,
    }])[FEATURES]
    p = float(model.predict_proba(row)[0, 1])
    st.metric("Churn probability", f"{p:.0%}")
    st.progress(min(p, 1.0))
    st.write("**Why:**")
    st.dataframe(explain(model, row), hide_index=True, width="stretch")
