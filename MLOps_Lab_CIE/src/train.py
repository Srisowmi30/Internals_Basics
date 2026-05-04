import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

DATA_PATH = "data/training_data.csv"

df = pd.read_csv(DATA_PATH)

X = df[["cement_kg", "water_ratio", "aggregate_size_mm", "curing_days"]]
y = df["concrete_strength_mpa"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

mlflow.set_experiment("civilspec-concrete-strength-mpa")

results = []

# Ridge
with mlflow.start_run(run_name="Ridge"):
    model1 = Ridge()
    model1.fit(X_train, y_train)
    preds = model1.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    mlflow.log_param("model", "Ridge")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.set_tag("project_phase", "model_selection")

    mlflow.sklearn.log_model(model1, "model")  

    results.append({"name": "Ridge", "mae": mae, "rmse": rmse})

# RandomForest
with mlflow.start_run(run_name="RandomForest"):
    model2 = RandomForestRegressor(random_state=42)
    model2.fit(X_train, y_train)
    preds = model2.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

    mlflow.log_param("model", "RandomForest")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.set_tag("project_phase", "model_selection")

    mlflow.sklearn.log_model(model2, "model")  

    results.append({"name": "RandomForest", "mae": mae, "rmse": rmse})

# Save best model
best = min(results, key=lambda x: x["rmse"])

import joblib
os.makedirs("models", exist_ok=True)

if best["name"] == "Ridge":
    joblib.dump(model1, "models/model.pkl")
else:
    joblib.dump(model2, "models/model.pkl")

# Save JSON
os.makedirs("results", exist_ok=True)

with open("results/step1_s1.json", "w") as f:
    json.dump({
        "experiment_name": "civilspec-concrete-strength-mpa",
        "models": results,
        "best_model": best["name"],
        "best_metric_name": "rmse",
        "best_metric_value": best["rmse"]
    }, f, indent=2)

print("✅ Step 1 done")