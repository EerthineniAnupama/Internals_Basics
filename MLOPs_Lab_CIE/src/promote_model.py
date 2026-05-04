import os
import json
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from mlflow.tracking import MlflowClient

# -----------------------------
# Config
# -----------------------------
MODEL_NAME = "testgenai-coverage-pct-predictor"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULT_PATH = os.path.join(BASE_DIR, "results", "step4_s7.json")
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
# MLflow Client
# -----------------------------
client = MlflowClient()

# -----------------------------
# Get Existing Versions
# -----------------------------
versions = client.search_model_versions(f"name='{MODEL_NAME}'")

# Sort versions
versions = sorted(versions, key=lambda v: int(v.version))

champion_version = int(versions[0].version)  # version 1

# Assign alias "champion" initially to version 1
client.set_registered_model_alias(
    name=MODEL_NAME,
    alias="champion",
    version=str(champion_version)
)

# -----------------------------
# Evaluate Champion (v1)
# -----------------------------
champion_uri = f"models:/{MODEL_NAME}/{champion_version}"
champion_model = mlflow.pyfunc.load_model(champion_uri)

champion_preds = champion_model.predict(X_test)
champion_rmse = mean_squared_error(y_test, champion_preds) ** 0.5

# -----------------------------
# Train Challenger (random_state=99)
# -----------------------------
challenger = RandomForestRegressor(
    n_estimators=100,
    random_state=99
)

challenger.fit(X_train, y_train)

challenger_preds = challenger.predict(X_test)
challenger_rmse = mean_squared_error(y_test, challenger_preds) ** 0.5

# -----------------------------
# Register Challenger (Version 2)
# -----------------------------
with mlflow.start_run(run_name="challenger_model"):
    mlflow.sklearn.log_model(challenger, "model")
    run_id = mlflow.active_run().info.run_id

model_uri = f"runs:/{run_id}/model"

registered = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME
)

challenger_version = int(registered.version)

# -----------------------------
# Compare & Promote
# -----------------------------
if challenger_rmse < champion_rmse:
    # Promote challenger
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=str(challenger_version)
    )
    action = "promoted"
    final_champion = challenger_version
else:
    action = "kept"
    final_champion = champion_version

# -----------------------------
# Save JSON
# -----------------------------
output = {
    "registered_model_name": MODEL_NAME,
    "alias_name": "champion",
    "champion_version": final_champion,
    "challenger_version": challenger_version,
    "action": action
}

with open(RESULT_PATH, "w") as f:
    json.dump(output, f, indent=4)

print("✅ Task 4 completed. Champion version:", final_champion)