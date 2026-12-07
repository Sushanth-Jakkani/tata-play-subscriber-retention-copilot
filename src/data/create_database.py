
import sqlite3
import pandas as pd
from pathlib import Path

# Database location
db_path = Path("data/tataplay.db")
db_path.parent.mkdir(parents=True, exist_ok=True)

# Connect to SQLite
conn = sqlite3.connect(db_path)

# Load cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Store datasets as SQLite tables
subscribers.to_sql(
    "subscribers", conn, if_exists="replace", index=False
)

recharges.to_sql(
    "recharges", conn, if_exists="replace", index=False
)

plans.to_sql(
    "plans", conn, if_exists="replace", index=False
)

# Verify tables
cursor = conn.cursor()

cursor.execute("""
SELECT name FROM sqlite_master
WHERE type='table'
""")

print("DATABASE TABLES:")
print(cursor.fetchall())

for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    print(f"{table}: {cursor.fetchone()[0]} rows")

conn.close()

print("\nSQLite database created successfully!")
