
import pandas as pd
from pathlib import Path

# Project paths
RAW = Path("data/raw")
CLEAN = Path("data/clean")
CLEAN.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 1. CLEAN SUBSCRIBERS
# --------------------------------------------------

subscribers = pd.read_csv(RAW / "subscribers.csv")

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Standardise auto-renew values
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert invalid ages into missing values
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100), "age"
] = float("nan")

# Save clean subscribers
subscribers.to_csv(
    CLEAN / "subscribers.csv", index=False
)

# --------------------------------------------------
# 2. CLEAN RECHARGES
# --------------------------------------------------

recharges = pd.read_csv(RAW / "recharges.csv")

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Keep only subscribers that exist
valid_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

# Standardise status
recharges["status"] = (
    recharges["status"].str.strip().str.lower()
)

# Convert recharge amounts into numeric values
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Rebuild invalid amounts using monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna()
rebuilt_count = invalid_amounts.sum()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"]
)

# Save clean recharges
recharges.to_csv(
    CLEAN / "recharges.csv", index=False
)

# --------------------------------------------------
# 3. COPY PLANS UNCHANGED
# --------------------------------------------------

plans = pd.read_csv(RAW / "plans.csv")

plans.to_csv(
    CLEAN / "plans.csv", index=False
)

# --------------------------------------------------
# 4. VALIDATION CHECKPOINTS
# --------------------------------------------------

print("\nSUBSCRIBER CLEANING")
print("Rows:", len(subscribers))
print("\nCity counts:")
print(subscribers["city"].value_counts())
print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())
print("\nMissing values:")
print(subscribers.isnull().sum())
print("\nChurn count:", subscribers["churned"].sum())
print(
    "Churn percentage:",
    round(subscribers["churned"].mean() * 100, 2)
)

print("\nRECHARGE CLEANING")
print("Rows:", len(recharges))
print("Amounts rebuilt:", rebuilt_count)
print("\nStatus counts:")
print(recharges["status"].value_counts())
print(
    "Successful recharge total:",
    recharges.loc[
        recharges["status"] == "success", "amount_inr"
    ].sum()
)

print("\nAll clean datasets saved successfully!")
