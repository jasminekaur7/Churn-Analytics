"""Unsupervised customer segmentation with K-Means."""
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

LABELS = ["Loyal base", "Steady customers", "Price-sensitive", "Flight risks"]


def segment_customers(df: pd.DataFrame, k: int = 4, seed: int = 42):
    f = pd.DataFrame({
        "tenure": df["tenure_months"],
        "monthly": df["monthly_charges"],
        "fiber": (df["internet_service"] == "Fiber optic").astype(int),
        "addons": (df["online_security"] == "Yes").astype(int) + (df["tech_support"] == "Yes").astype(int),
        "contract_len": df["contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2}),
    })
    X = StandardScaler().fit_transform(f)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    out = df.assign(cluster=km.labels_)
    # Name clusters by observed churn rate so labels are meaningful and stable
    order = out.groupby("cluster")["churned"].mean().sort_values().index.tolist()
    names = {c: LABELS[i] for i, c in enumerate(order)}
    out["segment"] = out["cluster"].map(names)
    profile = (out.groupby("segment").agg(customers=("customer_id", "count"),
                                          churn_rate=("churned", "mean"),
                                          avg_tenure=("tenure_months", "mean"),
                                          avg_monthly=("monthly_charges", "mean"))
               .reindex(LABELS[:k]).round(3).reset_index())
    return out[["customer_id", "segment"]], profile
