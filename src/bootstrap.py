"""Rebuild data, database and model if they are missing (makes cloud deploys one-click)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_artifacts():
    os.chdir(ROOT)                       # make relative paths work wherever the app is launched
    os.makedirs("data", exist_ok=True)   # git does not keep empty/ignored folders
    os.makedirs("models", exist_ok=True)
    import generate_data, load_db, train_model
    if not os.path.exists("data/raw_customers.csv"):
        generate_data.main()
    if not os.path.exists("data/churn.db"):
        load_db.main()
    if not (os.path.exists("models/churn_model.joblib") and os.path.exists("models/metrics.json")):
        train_model.main()
