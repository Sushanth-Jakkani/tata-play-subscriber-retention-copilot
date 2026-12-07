
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


ROOT = Path(__file__).resolve().parents[2]

# Load the existing data splits
train = pd.read_csv(ROOT / "outputs/splits/train.csv")
validation = pd.read_csv(ROOT / "outputs/splits/validation.csv")
test = pd.read_csv(ROOT / "outputs/splits/test.csv")

TARGET = "churned"
ID = "subscriber_id"
THRESHOLD = 0.30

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


def build_preprocessor():
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])


# Train the selected Random Forest pipeline
final_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        max_features=5,
        random_state=42
    ))
])

final_pipeline.fit(X_train, y_train)

# Save the complete pipeline
model_path = ROOT / "outputs" / "churn_model.joblib"
joblib.dump(final_pipeline, model_path)

print(f"Saved model: {model_path}")

# Generate predictions before reloading
probabilities_before = final_pipeline.predict_proba(X_test)[:, 1]
predictions_before = (
    probabilities_before >= THRESHOLD
).astype(int)

# Reload and verify
loaded_pipeline = joblib.load(model_path)

probabilities_after = loaded_pipeline.predict_proba(X_test)[:, 1]
predictions_after = (
    probabilities_after >= THRESHOLD
).astype(int)

probabilities_match = np.allclose(
    probabilities_before, probabilities_after
)

predictions_match = np.array_equal(
    predictions_before, predictions_after
)

print("\nMODEL RELOAD VERIFICATION")
print("Probabilities identical:", probabilities_match)
print("Predictions identical:", predictions_match)

if not probabilities_match or not predictions_match:
    raise RuntimeError("Reloaded model predictions do not match!")

# Create required test scores file
test_scores = pd.DataFrame({
    "subscriber_id": test[ID],
    "churn_probability": probabilities_after,
    "churned": test[TARGET]
})

scores_path = ROOT / "outputs" / "test_scores.csv"
test_scores.to_csv(scores_path, index=False)

print(f"\nSaved test scores: {scores_path}")
print("Test scores shape:", test_scores.shape)
print(test_scores.head())

# Random Forest feature importance
feature_names = (
    loaded_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    loaded_pipeline
    .named_steps["classifier"]
    .feature_importances_
)

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values("importance", ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(importance_df.head(5).to_string(index=False))

importance_path = ROOT / "outputs" / "rf_feature_importance.csv"
importance_df.to_csv(importance_path, index=False)

# Logistic Regression coefficients for comparison
logistic_pipeline = Pipeline([
    ("preprocessor", build_preprocessor()),
    ("classifier", LogisticRegression(
        C=100,
        max_iter=1000,
        random_state=42
    ))
])

logistic_pipeline.fit(X_train, y_train)

logistic_feature_names = (
    logistic_pipeline
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = (
    logistic_pipeline
    .named_steps["classifier"]
    .coef_[0]
)

coefficient_df = pd.DataFrame({
    "feature": logistic_feature_names,
    "coefficient": coefficients
})

print("\nLOGISTIC REGRESSION NUMERIC COEFFICIENTS")
print(
    coefficient_df[
        coefficient_df["feature"].isin(
            [f"numeric__{feature}" for feature in numeric_features]
        )
    ].to_string(index=False)
)

coefficient_df.to_csv(
    ROOT / "outputs" / "logistic_coefficients.csv",
    index=False
)

print("\nFINAL MODEL SAVING AND VERIFICATION COMPLETE!")
