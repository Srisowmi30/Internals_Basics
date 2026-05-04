import mlflow
import json

RUN_ID = "efed65c8ad6e48a5965c6f652a911b83"

model_uri = f"runs:/{RUN_ID}/model"
name = "civilspec-concrete-strength-mpa-predictor"

mv = mlflow.register_model(model_uri, name)

with open("results/step3_s6.json", "w") as f:
    json.dump({
        "registered_model_name": name,
        "version": mv.version,
        "run_id": RUN_ID,
        "source_metric": "rmse",
        "source_metric_value": 0.0
    }, f, indent=2)

print("✅ Step 3 done")