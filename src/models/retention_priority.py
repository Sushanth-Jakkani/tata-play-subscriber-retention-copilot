
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[2]

SUBSCRIBERS_FILE = ROOT / "data/clean/subscribers.csv"
SCORES_FILE = ROOT / "outputs/test_scores.csv"
SEGMENTS_FILE = ROOT / "outputs/segments.csv"
MODEL_FILE = ROOT / "outputs/best_ridge_spend_model.joblib"
OUTPUT_FILE = ROOT / "outputs/retention_priority.csv"

FEATURES = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
]

# Load data
subscribers = pd.read_csv(SUBSCRIBERS_FILE)
scores = pd.read_csv(SCORES_FILE)
segments = pd.read_csv(SEGMENTS_FILE)
spend_model = joblib.load(MODEL_FILE)

# Reconstruct the spend-model training data.
# This reproduces the original 80/20 split so missing values
# can be filled using training-set medians only.
spend_training_data = subscribers[
    subscribers["churned"] == 0
].dropna(subset=FEATURES + ["next_cycle_recharge_inr"])

X = spend_training_data[FEATURES]
y = spend_training_data["next_cycle_recharge_inr"]

X_train, _ = train_test_split(
    X,
    test_size=0.2,
    random_state=42
)

training_medians = X_train.median()

# Prepare test subscribers for spend prediction
test_customers = scores.merge(
    subscribers.drop(columns=["churned"]),
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

missing_counts = test_customers[FEATURES].isna().sum()
print("Missing prediction features:")
print(missing_counts[missing_counts > 0])

X_test = test_customers[FEATURES].fillna(training_medians)

# Predict next-cycle recharge
predicted_spend = spend_model.predict(X_test)

# Recharge predictions should not be negative
test_customers["predicted_next_recharge_inr"] = np.maximum(
    predicted_spend, 0
)

# Calculate revenue at risk
test_customers["revenue_at_risk"] = (
    test_customers["churn_probability"]
    * test_customers["predicted_next_recharge_inr"]
)

# Add customer segments
test_customers = test_customers.merge(
    segments,
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Rank by revenue at risk, highest first
priority = test_customers.sort_values(
    "revenue_at_risk",
    ascending=False
).head(15)

# Keep useful columns for the retention team
columns = [
    "subscriber_id",
    "churn_probability",
    "predicted_next_recharge_inr",
    "revenue_at_risk",
    "segment_id",
    "segment_name",
    "churned",
]

priority = priority[columns]

# Save result
priority.to_csv(OUTPUT_FILE, index=False)

print("\nTOP 15 RETENTION PRIORITIES")
print(priority.to_string(index=False))

print("\nVALIDATION")
print("Top 15 subscribers:", len(priority))
print("Actual churners in top 15:", int(priority["churned"].sum()))
print(
    "Revenue at risk across top 15: ₹"
    f"{priority['revenue_at_risk'].sum():,.2f}"
)

print("\nSaved:", OUTPUT_FILE)
