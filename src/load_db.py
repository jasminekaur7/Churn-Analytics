"""Step 2 - Clean the CSV and load it into a SQLite database using schema.sql."""
import sqlite3
import pandas as pd

DB = "data/churn.db"


def main():
    df = pd.read_csv("data/raw_customers.csv")

    # --- cleaning (the real Telco file has blank TotalCharges, so we handle it) ---
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["MonthlyCharges"] * df["tenure"])
    df = df.drop_duplicates("customerID")
    df["churned"] = (df["Churn"] == "Yes").astype(int)

    con = sqlite3.connect(DB)
    con.executescript(open("sql/schema.sql").read())

    df[["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure"]].set_axis(
        ["customer_id", "gender", "senior_citizen", "partner", "dependents", "tenure_months"], axis=1
    ).to_sql("customers", con, if_exists="append", index=False)

    df[["customerID", "PhoneService", "InternetService", "OnlineSecurity", "TechSupport"]].set_axis(
        ["customer_id", "phone_service", "internet_service", "online_security", "tech_support"], axis=1
    ).to_sql("services", con, if_exists="append", index=False)

    df[["customerID", "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]].set_axis(
        ["customer_id", "contract", "paperless_billing", "payment_method", "monthly_charges", "total_charges"], axis=1
    ).to_sql("billing", con, if_exists="append", index=False)

    df[["customerID", "churned"]].set_axis(["customer_id", "churned"], axis=1).to_sql(
        "churn_labels", con, if_exists="append", index=False
    )
    con.commit()
    n = con.execute("SELECT COUNT(*) FROM customer_360").fetchone()[0]
    print(f"Loaded {n:,} customers into {DB}")
    con.close()


if __name__ == "__main__":
    main()
