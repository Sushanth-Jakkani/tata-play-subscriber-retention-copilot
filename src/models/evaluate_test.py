
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

ROOT = Path(__file__).resolve().parents[2]

train = pd.read_csv(ROOT / "outputs/splits/train.csv")
test = pd.read_csv(ROOT / "outputs/splits/test.csv")

TARGET = "churned"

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

features = numeric_features + categorical_features

X_train = train[features]
y_train = train[TARGET]

X_test = test[features]
y_test = test[TARGET]

models = {
    "Logistic Regression": {
        "classifier": LogisticRegression(
            C=100,
            max_iter=1000,
            random_state=42
        ),
        "threshold": 0.20
    },
    "Random Forest": {
        "classifier": RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            max_features=5,
            random_state=42
        ),
        "threshold": 0.30
    }
}

results = []

for model_name, config in models.items():

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", config["classifier"])
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    threshold = config["threshold"]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    cost = (1200 * fn) + (300 * fp)

    results.append({
        "model": model_name,
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "business_cost": cost
    })

results_df = pd.DataFrame(results)

# Business baselines
actual_churners = int(y_test.sum())
actual_non_churners = len(y_test) - actual_churners

no_action_cost = actual_churners * 1200
offer_all_cost = actual_non_churners * 300

print("\nFINAL TEST RESULTS")
print(results_df.to_string(index=False))

print("\nBUSINESS BASELINES")
print(f"No-action cost: ₹{no_action_cost:,}")
print(f"Offer-all cost: ₹{offer_all_cost:,}")

output_path = ROOT / "outputs" / "test_model_results.csv"
results_df.to_csv(output_path, index=False)

print(f"\nSaved results to: {output_path}")
