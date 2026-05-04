import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# Setup
# -----------------------------
EXPERIMENT_NAME = "testgenai-coverage-pct"
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULT_PATH = os.path.join(BASE_DIR, "results", "step1_s1.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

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
# Metrics Function
# -----------------------------
def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2

# -----------------------------
# MLflow Setup
# -----------------------------
mlflow.set_experiment(EXPERIMENT_NAME)

results = []

# -----------------------------
# 1. Lasso Model
# -----------------------------
with mlflow.start_run(run_name="Lasso"):
    lasso = Lasso(alpha=0.1, random_state=42)
    lasso.fit(X_train, y_train)

    preds = lasso.predict(X_test)
    mae, rmse, r2 = evaluate(y_test, preds)

    # Log params
    mlflow.log_param("model", "Lasso")
    mlflow.log_param("alpha", 0.1)

    # Log metrics
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)

    # Tag
    mlflow.set_tag("priority", "high")

    # Save model
    mlflow.sklearn.log_model(lasso, "model")
    mlflow.sklearn.save_model(lasso, os.path.join(MODEL_DIR, "lasso_model"))

    results.append({
        "name": "Lasso",
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })

# -----------------------------
# 2. Random Forest Model
# -----------------------------
with mlflow.start_run(run_name="RandomForest"):
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    preds = rf.predict(X_test)
    mae, rmse, r2 = evaluate(y_test, preds)

    # Log params
    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)

    # Log metrics
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)

    # Tag
    mlflow.set_tag("priority", "high")

    # Save model
    mlflow.sklearn.log_model(rf, "model")
    mlflow.sklearn.save_model(rf, os.path.join(MODEL_DIR, "rf_model"))

    results.append({
        "name": "RandomForest",
        "mae": mae,
        "rmse": rmse,
        "r2": r2
    })

# -----------------------------
# Select Best Model (by RMSE)
# -----------------------------
best = min(results, key=lambda x: x["rmse"])

output = {
    "experiment_name": EXPERIMENT_NAME,
    "models": results,
    "best_model": best["name"],
    "best_metric_name": "rmse",
    "best_metric_value": best["rmse"]
}

# -----------------------------
# Save JSON
# -----------------------------
with open(RESULT_PATH, "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 1 completed. Results saved to:", RESULT_PATH)