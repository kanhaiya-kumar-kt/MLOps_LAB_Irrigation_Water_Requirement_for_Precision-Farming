import argparse
from pathlib import Path
import joblib
import pandas as pd
from features import RAW_FEATURES, engineer_features
import json

def main():
    parser = argparse.ArgumentParser(description="Predict irrigation water requirement.")
    parser.add_argument("--input", required=True, help="Input CSV path")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--model", default="artifacts/best_pipeline.joblib")
    args = parser.parse_args()

    data = pd.read_csv(args.input)
    missing = [c for c in RAW_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    model = joblib.load(args.model)
    metadata_path = Path(args.model).with_name("model_metadata.json")
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {"feature_set": "engineered"}
    x = data[RAW_FEATURES].copy() if metadata.get("feature_set") == "raw" else engineer_features(data)
    predictions = model.predict(x)
    result = pd.DataFrame({
        "record_id": data["record_id"] if "record_id" in data else range(len(data)),
        "prediction": predictions
    })
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Saved predictions to {args.output}")

if __name__ == "__main__":
    main()
