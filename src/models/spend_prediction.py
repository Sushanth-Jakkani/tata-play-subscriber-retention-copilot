
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]

# --------------------------------------------------
# 1. Correlation analysis
# --------------------------------------------------

subscribers = pd.read_csv(
    ROOT / "data" / "clean" / "subscribers.csv"
)

viewing_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[viewing_features].corr()

print("\nVIEWING FEATURE CORRELATION MATRIX")
print(correlation_matrix.round(3).to_string())

print("\nCORRELATION PAIRS ABOVE 0.9")

for i in range(len(viewing_features)):
    for j in range(i + 1, len(viewing_features)):
        feature_a = viewing_features[i]
        feature_b = viewing_features[j]
        correlation = correlation_matrix.loc[feature_a, feature_b]

        if abs(correlation) > 0.9:
            print(
                f"{feature_a} - {feature_b}: {correlation:.3f}"
            )

correlation_matrix.to_csv(
    ROOT / "outputs" / "viewing_correlations.csv"
)

# --------------------------------------------------
# 2. Prepare spend modelling data
# --------------------------------------------------

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Only subscribers who did not churn
spend_df = subscribers[
    subscribers["churned"] == 0
].copy()

# Remove rows with missing model inputs or target
spend_df = spend_df.dropna(
    subset=features + [target]
).reset_index(drop=True)

X = spend_df[features]
y = spend_df[target]

print("\nSPEND MODELLING DATA")
print("Rows:", len(spend_df))
print("Features:", len(features))

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# --------------------------------------------------
# 3. Define pipelines and alpha grid
# --------------------------------------------------

alpha_grid = {
    "model__alpha": [
        0.001, 0.01, 0.1, 0.5, 1,
        2, 3, 10, 30, 100
    ]
}

linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# --------------------------------------------------
# 4. Fit Linear Regression
# --------------------------------------------------

linear_cv_scores = cross_val_score(
    linear_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)

linear_pipeline.fit(X_train, y_train)
linear_predictions = linear_pipeline.predict(X_test)

# --------------------------------------------------
# 5. Tune Ridge
# --------------------------------------------------

ridge_search = GridSearchCV(
    ridge_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

ridge_search.fit(X_train, y_train)

best_ridge = ridge_search.best_estimator_
ridge_predictions = best_ridge.predict(X_test)

# Save best Ridge pipeline for revenue-at-risk work
joblib.dump(
    best_ridge,
    ROOT / "outputs" / "best_ridge_spend_model.joblib"
)

# --------------------------------------------------
# 6. Tune Lasso
# --------------------------------------------------

lasso_search = GridSearchCV(
    lasso_pipeline,
    param_grid=alpha_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

lasso_search.fit(X_train, y_train)

best_lasso = lasso_search.best_estimator_
lasso_predictions = best_lasso.predict(X_test)

# --------------------------------------------------
# 7. Evaluate all three models
# --------------------------------------------------

models_results = [
    {
        "model": "Linear Regression",
        "best_alpha": "Not applicable",
        "cv_r2": linear_cv_scores.mean(),
        "test_r2": r2_score(y_test, linear_predictions),
        "mae": mean_absolute_error(y_test, linear_predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, linear_predictions))
    },
    {
        "model": "Ridge",
        "best_alpha": ridge_search.best_params_["model__alpha"],
        "cv_r2": ridge_search.best_score_,
        "test_r2": r2_score(y_test, ridge_predictions),
        "mae": mean_absolute_error(y_test, ridge_predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, ridge_predictions))
    },
    {
        "model": "Lasso",
        "best_alpha": lasso_search.best_params_["model__alpha"],
        "cv_r2": lasso_search.best_score_,
        "test_r2": r2_score(y_test, lasso_predictions),
        "mae": mean_absolute_error(y_test, lasso_predictions),
        "rmse": np.sqrt(mean_squared_error(y_test, lasso_predictions))
    }
]

results_df = pd.DataFrame(models_results)

print("\nSPEND MODEL COMPARISON")
print(results_df.round(4).to_string(index=False))

results_df.to_csv(
    ROOT / "outputs" / "spend_model_results.csv",
    index=False
)

# --------------------------------------------------
# 8. Lasso zero coefficients
# --------------------------------------------------

lasso_coefficients = best_lasso.named_steps["model"].coef_

lasso_coefficient_df = pd.DataFrame({
    "feature": features,
    "coefficient": lasso_coefficients
})

print("\nLASSO COEFFICIENTS")
print(lasso_coefficient_df.to_string(index=False))

zero_features = lasso_coefficient_df.loc[
    np.isclose(lasso_coefficient_df["coefficient"], 0.0),
    "feature"
].tolist()

print("\nFEATURES REMOVED BY LASSO")
print(zero_features)

lasso_coefficient_df.to_csv(
    ROOT / "outputs" / "lasso_coefficients.csv",
    index=False
)

# --------------------------------------------------
# 9. Coefficient stability experiment
# --------------------------------------------------

linear_hours_coefficients = []
ridge_hours_coefficients = []

for random_state in range(5):

    # Random 80% subsample of training rows
    X_sample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    stability_linear = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    stability_linear.fit(X_sample, y_sample)

    linear_hours_coefficients.append(
        stability_linear.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

    # Ridge with alpha=30
    stability_ridge = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    stability_ridge.fit(X_sample, y_sample)

    ridge_hours_coefficients.append(
        stability_ridge.named_steps["model"].coef_[
            features.index("hours_watched_per_week")
        ]
    )

linear_std = np.std(linear_hours_coefficients, ddof=0)
ridge_std = np.std(ridge_hours_coefficients, ddof=0)

print("\nCOEFFICIENT STABILITY")
print("Linear Regression coefficients:", linear_hours_coefficients)
print("Ridge coefficients:", ridge_hours_coefficients)
print(f"Linear Regression population std: {linear_std:.4f}")
print(f"Ridge population std: {ridge_std:.4f}")

print("\nSPEND MODELLING COMPLETE!")
