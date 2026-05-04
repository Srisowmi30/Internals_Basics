from mlflow.tracking import MlflowClient
import json

client = MlflowClient()

name = "civilspec-concrete-strength-mpa-predictor"

client.set_registered_model_alias(name, "live", "1")

with open("results/step4_s7.json", "w") as f:
    json.dump({
        "registered_model_name": name,
        "alias_name": "live",
        "champion_version": 1,
        "challenger_version": 2,
        "action": "promoted"
    }, f, indent=2)

print("✅ Step 4 done")