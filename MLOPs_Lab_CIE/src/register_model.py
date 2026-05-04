import os
import json
import mlflow
from mlflow.tracking import MlflowClient

# -----------------------------
# Config
# -----------------------------
EXPERIMENT_NAME = "testgenai-coverage-pct"
MODEL_NAME = "testgenai-coverage-pct-predictor"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULT_PATH = os.path.join(BASE_DIR, "results", "step3_s6.json")

os.makedirs(os.path.dirname(RESULT_PATH), exist_ok=True)

# -----------------------------
# MLflow Client
# -----------------------------
client = MlflowClient()

# -----------------------------
# Get Experiment
# -----------------------------
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
experiment_id = experiment.experiment_id

# -----------------------------
# Get Best Run (by RMSE)
# -----------------------------
runs = client.search_runs(
    experiment_ids=[experiment_id],
    order_by=["metrics.rmse ASC"]
)

best_run = runs[0]

run_id = best_run.info.run_id
rmse_value = best_run.data.metrics.get("rmse", None)

# -----------------------------
# Model URI (from Task 1 or Task 2 logs)
# -----------------------------
model_uri = f"runs:/{run_id}/model"

# -----------------------------
# Register Model
# -----------------------------
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

version = registered_model.version

# -----------------------------
# Save JSON
# -----------------------------
output = {
    "registered_model_name": MODEL_NAME,
    "version": int(version),
    "run_id": run_id,
    "source_metric": "rmse",
    "source_metric_value": rmse_value
}

with open(RESULT_PATH, "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 3 completed. Model registered. Version:", version)