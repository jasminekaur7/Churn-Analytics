"""Step 3 - Run every query in sql/analysis.sql and print the result tables."""
import re
import sqlite3
import pandas as pd

con = sqlite3.connect("data/churn.db")
text = open("sql/analysis.sql").read()
for block in re.split(r"-- name: ", text)[1:]:
    title, query = block.split("\n", 1)
    print(f"\n=== {title.strip()} ===")
    print(pd.read_sql_query(query, con).to_string(index=False))
