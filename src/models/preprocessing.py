
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


ROOT = Path(__file__).resolve().parents[2]

TRAIN_PATH = ROOT / "outputs" / "splits" / "train.csv"
VAL_PATH = ROOT / "outputs" / "splits" / "validation.csv"

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)


# 1. Define the approved features
NUMERIC_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CATEGORICAL_FEATURES = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]

TARGET = "churned"


# 2. Separate features and target
X_train = train_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_train = train_df[TARGET]

X_val = val_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y_val = val_df[TARGET]


# 3. Create preprocessing pipelines
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])


preprocessor = ColumnTransformer(transformers=[
    ("numeric", numeric_pipeline, NUMERIC_FEATURES),
    ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
])


# 4. Fit ONLY on training data
X_train_transformed = preprocessor.fit_transform(X_train)
X_val_transformed = preprocessor.transform(X_val)


print("\n========== CORRECT PREPROCESSING ==========")
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)

print(
    "Missing values after preprocessing:",
    pd.isna(X_train_transformed).sum()
)

# Check learned values
age_median = preprocessor.named_transformers_[
    "numeric"
].named_steps["imputer"].statistics_[1]

tenure_scaler_mean = preprocessor.named_transformers_[
    "numeric"
].named_steps["scaler"].mean_[0]

full_tenure_mean = pd.concat([
    train_df["tenure_months"],
    val_df["tenure_months"]
]).mean()

print("Training median age:", age_median)
print("Training scaler mean for tenure:", tenure_scaler_mean)
print("Train + validation tenure mean:", full_tenure_mean)


# 5. Demonstrate data leakage
# These two columns must NOT be used in the final model.
LEAKAGE_NUMERIC = NUMERIC_FEATURES + [
    "next_cycle_recharge_inr"
]

LEAKAGE_CATEGORICAL = CATEGORICAL_FEATURES + [
    "closure_request_logged"
]


def create_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("numeric", numeric_pipe, numeric_features),
        ("categorical", categorical_pipe, categorical_features),
    ])


# Correct model experiment
correct_preprocessor = create_preprocessor(
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES
)

correct_model = Pipeline(steps=[
    ("preprocessor", correct_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )),
])

correct_model.fit(X_train, y_train)
correct_predictions = correct_model.predict(X_val)


# Leakage model experiment
leakage_features = LEAKAGE_NUMERIC + LEAKAGE_CATEGORICAL

X_train_leak = train_df[leakage_features]
X_val_leak = val_df[leakage_features]

leakage_preprocessor = create_preprocessor(
    LEAKAGE_NUMERIC,
    LEAKAGE_CATEGORICAL
)

leakage_model = Pipeline(steps=[
    ("preprocessor", leakage_preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )),
])

leakage_model.fit(X_train_leak, y_train)
leakage_predictions = leakage_model.predict(X_val_leak)


# 6. Compare results
print("\n========== DATA LEAKAGE EXPERIMENT ==========")

print("\nCorrect model:")
print("Validation accuracy:",
      round(accuracy_score(y_val, correct_predictions), 4))
print("Validation F1:",
      round(f1_score(y_val, correct_predictions), 4))

print("\nModel with leakage columns:")
print("Validation accuracy:",
      round(accuracy_score(y_val, leakage_predictions), 4))
print("Validation F1:",
      round(f1_score(y_val, leakage_predictions), 4))

print("\nLeakage columns used:")
print("- closure_request_logged")
print("- next_cycle_recharge_inr")
