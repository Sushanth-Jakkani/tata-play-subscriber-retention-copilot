
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV
)


ROOT = Path(__file__).resolve().parents[2]

train_df = pd.read_csv(ROOT / "outputs/splits/train.csv")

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

X_train = train_df[features]
y_train = train_df["churned"]


# 1. Preprocessing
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


# 2. Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 3. Logistic Regression tuning
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\n========== LOGISTIC REGRESSION TUNING ==========")

logistic_search.fit(X_train, y_train)

print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 4))


# 4. Random Forest tuning
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        random_state=42
    ))
])

rf_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    return_train_score=True
)

print("\n========== RANDOM FOREST TUNING ==========")

rf_search.fit(X_train, y_train)

print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 4))


# 5. Save all cross-validation results
logistic_results = pd.DataFrame(logistic_search.cv_results_)
logistic_results["model"] = "Logistic Regression"

rf_results = pd.DataFrame(rf_search.cv_results_)
rf_results["model"] = "Random Forest"

combined_results = pd.concat(
    [logistic_results, rf_results],
    ignore_index=True
)

output_path = ROOT / "outputs" / "cross_validation_results.csv"

combined_results.to_csv(output_path, index=False)

print("\nResults saved to:", output_path)
