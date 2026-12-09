"""Step 1 - Create a realistic telecom customer dataset (synthetic).

The columns mirror the public IBM/Kaggle "Telco Customer Churn" dataset, so you can
later replace data/raw_customers.csv with the real file and every other step still works.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 7000


def main():
    tenure = np.clip(rng.exponential(scale=28, size=N).astype(int) + 1, 1, 72)

    # Longer-tenure customers are more likely to be on longer contracts
    p_long = np.clip(tenure / 90, 0.05, 0.75)
    contract = np.where(
        rng.random(N) < 0.55 - p_long * 0.5,
        "Month-to-month",
        np.where(rng.random(N) < 0.45, "One year", "Two year"),
    )

    internet = rng.choice(["DSL", "Fiber optic", "No"], size=N, p=[0.34, 0.44, 0.22])
    has_net = internet != "No"
    phone = np.where(rng.random(N) < 0.90, "Yes", "No")

    def addon(p):
        return np.where(has_net, np.where(rng.random(N) < p, "Yes", "No"), "No internet service")

    online_security = addon(0.35)
    tech_support = addon(0.38)

    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        size=N, p=[0.34, 0.23, 0.22, 0.21],
    )
    paperless = np.where(rng.random(N) < 0.59, "Yes", "No")

    base = np.select([internet == "DSL", internet == "Fiber optic"], [45, 80], default=20)
    monthly = np.clip(base + np.where(phone == "Yes", 5, 0) + rng.normal(0, 8, N), 18, 120).round(2)
    total = (monthly * tenure + rng.normal(0, 20, N)).clip(min=monthly).round(2)

    senior = (rng.random(N) < 0.16).astype(int)
    partner = np.where(rng.random(N) < 0.48, "Yes", "No")
    dependents = np.where(rng.random(N) < 0.30, "Yes", "No")
    gender = rng.choice(["Female", "Male"], size=N)

    # Hidden "true" churn behaviour the model has to discover
    z = (
        -1.65
        + 1.25 * (contract == "Month-to-month")
        - 0.95 * (contract == "Two year")
        - 0.04 * tenure
        + 0.85 * (internet == "Fiber optic")
        + 0.50 * (payment == "Electronic check")
        + 0.55 * (tech_support == "No")
        + 0.35 * (online_security == "No")
        + 0.012 * (monthly - 65)
        + 0.30 * senior
        + rng.normal(0, 0.6, N)
    )
    churn = np.where(rng.random(N) < 1 / (1 + np.exp(-z)), "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:05d}" for i in range(1, N + 1)],
        "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
        "tenure": tenure, "PhoneService": phone, "InternetService": internet,
        "OnlineSecurity": online_security, "TechSupport": tech_support,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total, "Churn": churn,
    })
    df.to_csv("data/raw_customers.csv", index=False)
    print(f"Saved {len(df):,} rows | churn rate = {(df.Churn == 'Yes').mean():.1%}")


if __name__ == "__main__":
    main()
