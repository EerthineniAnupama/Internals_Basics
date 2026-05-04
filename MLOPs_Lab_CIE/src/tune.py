import os
import json
import random
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -----------------------------
# Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULT_PATH = os.path.join(BASE_DIR, "results", "step2_s2.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

# -----------------------------
# Load Data
# -----------------------------
df = pd.read_csv(DATA_PATH)

X = df.drop("coverage_pct", axis=1)
y = df["coverage_pct"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# Parameter Grid
# -----------------------------
param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5]
}

# Convert to random search space
all_combinations = []
for n in param_grid["n_estimators"]:
    for d in param_grid["max_depth"]:
        for s in param_grid["min_samples_split"]:
            all_combinations.append({
                "n_estimators": n,
                "max_depth": d,
                "min_samples_split": s
            })

# Shuffle for random search
random.seed(42)
random.shuffle(all_combinations)

# You can limit trials if needed (but better use all)
trials = all_combinations
total_trials = len(trials)

# -----------------------------
# MLflow Setup
# -----------------------------
mlflow.set_experiment("testgenai-coverage-pct")

best_rmse = float("inf")
best_params = None
best_mae = None
best_cv_mae = None

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# -----------------------------
# Parent Run
# -----------------------------
with mlflow.start_run(run_name="tuning-testgenai") as parent_run:

    for i, params in enumerate(trials):

        with mlflow.start_run(run_name=f"trial_{i}", nested=True):

            cv_mae_scores = []
            cv_rmse_scores = []

            # 5-fold CV
            for train_idx, val_idx in kf.split(X_train):
                X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                model = RandomForestRegressor(
                    n_estimators=params["n_estimators"],
                    max_depth=params["max_depth"],
                    min_samples_split=params["min_samples_split"],
                    random_state=42
                )

                model.fit(X_tr, y_tr)
                preds = model.predict(X_val)

                mae = mean_absolute_error(y_val, preds)
                rmse = mean_squared_error(y_val, preds) ** 0.5

                cv_mae_scores.append(mae)
                cv_rmse_scores.append(rmse)

            avg_mae = sum(cv_mae_scores) / len(cv_mae_scores)
            avg_rmse = sum(cv_rmse_scores) / len(cv_rmse_scores)

            # Log params
            mlflow.log_params(params)

            # Log metrics
            mlflow.log_metric("cv_mae", avg_mae)
            mlflow.log_metric("cv_rmse", avg_rmse)

            # Track best
            if avg_rmse < best_rmse:
                best_rmse = avg_rmse
                best_params = params
                best_cv_mae = avg_mae

    # -----------------------------
    # Train Best Model on full train set
    # -----------------------------
    best_model = RandomForestRegressor(
        **best_params,
        random_state=42
    )

    best_model.fit(X_train, y_train)
    preds = best_model.predict(X_test)

    test_mae = mean_absolute_error(y_test, preds)

    # Save best model
    mlflow.sklearn.log_model(best_model, "best_model")
    mlflow.sklearn.save_model(best_model, os.path.join(MODEL_DIR, "best_rf_tuned"))

    best_mae = test_mae

# -----------------------------
# Save JSON
# -----------------------------
output = {
    "search_type": "random",
    "n_folds": 5,
    "total_trials": total_trials,
    "best_params": best_params,
    "best_mae": best_mae,
    "best_cv_mae": best_cv_mae,
    "parent_run_name": "tuning-testgenai"
}

with open(RESULT_PATH, "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 2 completed. Results saved to:", RESULT_PATH)