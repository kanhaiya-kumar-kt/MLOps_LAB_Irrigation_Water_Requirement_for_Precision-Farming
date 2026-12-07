# Set 06 – Irrigation Water Requirement MLOps

## Setup
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Generate V1 and V2
```bash
python src/generate_data.py
```

## Run training, feature-store creation and locked evaluation
```bash
python src/train.py
```

Outputs include:
- `data/processed/feature_store.csv`
- `artifacts/best_pipeline.joblib`
- `artifacts/model_metadata.json`
- `artifacts/validation_comparison.csv`
- `artifacts/locked_test_metrics.csv`
- `mlruns/` (MLflow tracking data)

## Prefect automation
```bash
python src/flow.py
```

## Start API
```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000
```

## API demonstrations (use curl, not Swagger UI)
Valid request 1:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"field_area\":2,\"soil_moisture\":25,\"forecast_temperature\":32,\"forecast_rainfall\":5,\"wind_speed\":10,\"crop_stage\":3,\"irrigation_efficiency\":80,\"sandy_soil\":0}"
```
Valid request 2:
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"field_area\":4,\"soil_moisture\":18,\"forecast_temperature\":39,\"forecast_rainfall\":1,\"wind_speed\":20,\"crop_stage\":4,\"irrigation_efficiency\":70,\"sandy_soil\":1}"
```
Invalid request (field_area must be positive):
```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"field_area\":0,\"soil_moisture\":25,\"forecast_temperature\":32,\"forecast_rainfall\":5,\"wind_speed\":10,\"crop_stage\":3,\"irrigation_efficiency\":80,\"sandy_soil\":0}"
```
Health:
```bash
curl http://127.0.0.1:8000/health
```

## Batch prediction
```bash
python src/predict.py --input sample_input.csv --output predictions.csv
```

## MLflow UI
```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000.

## Important implementation notes
- `record_id` and the target are excluded from model inputs.
- Feature engineering is shared by training and inference.
- Scalers are fitted only within the training pipeline.
- Model selection uses validation RMSE; test partitions are held out until final evaluation.
- Run the generation script and training script before starting the API.
- Commit generated datasets, feature store, metrics, and model artifact to the submission repository as required by your examiner.
- For a production MLflow Registry, configure a registry-capable backend (for example, a database-backed tracking server); a local file store may not support model registry operations in every MLflow version.
