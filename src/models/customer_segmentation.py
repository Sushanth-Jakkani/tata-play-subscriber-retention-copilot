
from pathlib import Path

import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

df = pd.read_csv(ROOT / "data/clean/modeling_data.csv")

features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features].copy()

# Scale the features before clustering
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test different K values
results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = kmeans.fit_predict(X_scaled)

    results.append({
        "k": k,
        "inertia": kmeans.inertia_,
        "silhouette_score": silhouette_score(
            X_scaled, labels
        )
    })

results_df = pd.DataFrame(results)

print("\nK-MEANS EVALUATION")
print(results_df.to_string(index=False))

results_df.to_csv(
    ROOT / "outputs" / "kmeans_evaluation.csv",
    index=False
)

# Fit final model with K=4
final_kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

df["segment"] = final_kmeans.fit_predict(X_scaled)

# Create segment profiles
profiles = df.groupby("segment").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_weekly_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(2)

print("\nFULL K=4 SEGMENT PROFILES")
print(profiles.to_string())

# Business names based on the observed profiles
segment_names = {
    0: "Low-Engagement Established",
    1: "Stable Regular Subscribers",
    2: "Premium Engaged Subscribers",
    3: "Newer At-Risk Subscribers"
}

df["segment_name"] = df["segment"].map(segment_names)

# Save the required subscriber-level segment file
segments_output = df[[
    "subscriber_id", "segment", "segment_name"
]].rename(columns={"segment": "segment_id"})

segments_output.to_csv(
    ROOT / "outputs" / "segments.csv",
    index=False
)

profiles.to_csv(
    ROOT / "outputs" / "segment_profiles.csv"
)

# Assign the new subscriber manually using centroid distances
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

distances = np.linalg.norm(
    final_kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_segment = int(np.argmin(distances))
predicted_segment = int(final_kmeans.predict(new_scaled)[0])

print("\nNEW SUBSCRIBER CENTROID DISTANCES")

for segment_id, distance in enumerate(distances):
    print(
        f"Segment {segment_id} "
        f"({segment_names[segment_id]}): {distance:.4f}"
    )

print("\nManual nearest segment:", nearest_segment)
print("KMeans.predict segment:", predicted_segment)
print("Assigned name:", segment_names[predicted_segment])

assert nearest_segment == predicted_segment

print("\nSEGMENT CSV SAVED SUCCESSFULLY!")
print(segments_output.head())

