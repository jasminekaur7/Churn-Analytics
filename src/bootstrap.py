"""Rebuild data, database and model if they are missing (makes cloud deploys one-click)."""
import os
import generate_data, load_db, train_model


def ensure_artifacts():
    if not os.path.exists("data/raw_customers.csv"):
        generate_data.main()
    if not os.path.exists("data/churn.db"):
        load_db.main()
    if not (os.path.exists("models/churn_model.joblib") and os.path.exists("models/metrics.json")):
        train_model.main()
