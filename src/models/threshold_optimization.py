
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score


ROOT = Path(__file__).resolve().parents[2]

# Load the existing splits
train = pd.read_csv(ROOT / "outputs/splits/train.csv")
validation = pd.read_csv(ROOT / "outputs/splits/validation.csv")

TARGET = "churned"
ID = "subscriber_id"

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

feature_columns = numeric_features + categorical_features

X_train = train[feature_columns]
y_train = train[TARGET]

X_val = validation[feature_columns]
y_val = validation[TARGET]

# Preprocessing: fit only on training data
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

# Tuned models from GridSearchCV
models = {
    "Logistic Regression": LogisticRegression(
        C=100,
        max_iter=1000,
        random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        max_features=5,
        random_state=42
    )
}

thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

results = []

for model_name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_val, predictions, zero_division=0
        )
        recall = recall_score(
            y_val, predictions, zero_division=0
        )
        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "model": model_name,
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "business_cost": cost
        })

results_df = pd.DataFrame(results)

# Save all threshold results
output_path = ROOT / "outputs" / "threshold_results.csv"
results_df.to_csv(output_path, index=False)

# Find the minimum-cost threshold for each model.
# If costs tie, prefer higher recall, then higher F1.
best_results = (
    results_df.sort_values(
        ["model", "business_cost", "recall", "f1"],
        ascending=[True, True, False, False]
    )
    .groupby("model", as_index=False)
    .first()
)

print("\nTHRESHOLD OPTIMIZATION RESULTS")
print(best_results.to_string(index=False))

print(f"\nSaved results to: {output_path}")
