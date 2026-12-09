# Retention Decision Engine

Not just "who will churn" - **who should we contact, and is it worth the money?**

SQL analytics -> calibrated ML model -> expected-value campaign optimiser -> survival analysis -> customer
segmentation -> FastAPI service + Streamlit dashboard, with tests, Docker and CI.

**Data note:** the dataset is simulated with the same columns as the public IBM/Kaggle "Telco Customer Churn"
file. To use the real data, save that CSV as `data/raw_customers.csv`, delete `data/churn.db` and
`models/churn_model.joblib`, and rerun. Say "simulated" on your resume until you have done this.

**Live demo:** https://churn-analyticss.streamlit.app/

## Run it
```bash
pip install -r requirements.txt
python src/generate_data.py   # 1. data (skip if using the real CSV)
python src/load_db.py         # 2. clean + load into SQLite with a normalised schema
python src/run_queries.py     # 3. SQL analysis (CTEs, window functions)
python src/train_model.py     # 4. train, benchmark, save model
streamlit run app.py          # 5. dashboard
uvicorn api.main:app --reload # 6. API docs at http://127.0.0.1:8000/docs
pytest -q                     # 7. tests
```
The app and API rebuild any missing data/model on first start, so deployment needs no extra steps.

## What makes it different from a basic churn project
| Feature | File | Why it matters |
|---|---|---|
| Expected-value campaign planner with budget | `src/economics.py` | Turns predictions into a money decision |
| Calibrated probabilities + Brier score + top-20% capture | `src/train_model.py` | Probabilities must be trustworthy to do EV maths |
| Kaplan-Meier survival with censoring (from scratch) | `src/survival.py` | Correct handling of customers who haven't left yet |
| K-Means customer segments | `src/segment.py` | Business-friendly personas |
| Exact per-customer explanations | `src/explain.py` | Retention teams need reasons, not just scores |
| REST API with validation | `api/main.py` | Shows how a model is actually served |
| Tests, Dockerfile, GitHub Actions CI | `tests/`, `Dockerfile`, `.github/` | Engineering maturity |
| Normalised SQL schema, view, window-function queries | `sql/` | Core SQL skill |

## Learn it in this order
1. `sql/schema.sql` and `sql/analysis.sql` - keys, joins, CTEs, RANK, running totals.
2. `src/train_model.py` - pipelines, encoding, ROC-AUC vs PR-AUC vs Brier, lift.
3. `src/economics.py` - derive the EV formula yourself on paper first.
4. `src/survival.py` - why censoring matters; verify the test by hand.
5. `src/explain.py` - why a linear model's contributions are exact.
6. `api/main.py` and `app.py` - Pydantic validation, caching, serving.

## Interview questions you should be able to answer
1. Why did you pick Logistic Regression over Gradient Boosting when both scored about the same?
2. Why does the campaign planner need calibrated probabilities, and how did you check?
3. What is censoring, and what goes wrong if you ignore it?
4. How would you choose the offer success rate in real life? (A/B test.)
5. What would break if the real data's churn rate were 5% instead of 28%?

## Extension ideas
- Run an A/B test simulation to estimate offer success rate with confidence intervals.
- Move the database to PostgreSQL and add a stored procedure plus audit trigger.
- Add drift monitoring: compare live feature distributions with training data.
