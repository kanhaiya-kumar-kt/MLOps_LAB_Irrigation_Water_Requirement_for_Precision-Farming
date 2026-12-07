import argparse, json, os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.model_selection import train_test_split, ParameterGrid
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from features import RAW_FEATURES, TARGET, engineer_features

def split_data(df):
    train, temp = train_test_split(df, test_size=0.40, random_state=21)
    val, test = train_test_split(temp, test_size=0.50, random_state=21)
    return train, val, test

def metrics(y, pred):
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    return {
        "RMSE": float(mean_squared_error(y, pred) ** 0.5),
        "MAE": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred))
    }

def build_pipeline(model):
    return Pipeline([("scale", StandardScaler()), ("model", model)])

def log_mlflow(run_name, params, scores, model, dataset_version, feature_set):
    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.set_experiment("irrigation-water-requirement")
        with mlflow.start_run(run_name=run_name):
            mlflow.log_param("dataset_version", dataset_version)
            mlflow.log_param("feature_set", feature_set)
            mlflow.log_params(params)
            mlflow.log_metrics(scores)
            mlflow.sklearn.log_model(model, artifact_path="model")
    except ImportError:
        pass

def run_training(raw_dir="data/raw", output_dir="artifacts"):
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "V1": pd.read_csv(raw_dir / "irrigation_v1.csv"),
        "V2": pd.read_csv(raw_dir / "irrigation_v2.csv")
    }

    # Reproducible splits, persisted for data lineage and audit.
    splits = {}
    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)
    for version, frame in datasets.items():
        tr, va, te = split_data(frame)
        splits[version] = (tr, va, te)
        tr.to_csv(processed_dir / f"{version.lower()}_train.csv", index=False)
        va.to_csv(processed_dir / f"{version.lower()}_validation.csv", index=False)
        te.to_csv(processed_dir / f"{version.lower()}_test.csv", index=False)

    combined = pd.concat(
        [frame.assign(dataset_version=version) for version, frame in datasets.items()],
        ignore_index=True
    )
    feature_frame = engineer_features(combined)
    feature_store = pd.concat([
        combined[["record_id", "dataset_version", TARGET]].reset_index(drop=True),
        feature_frame.reset_index(drop=True)
    ], axis=1)
    feature_store.to_csv(processed_dir / "feature_store.csv", index=False)

    # Candidate selection on pooled validation data only.
    train_df = pd.concat([splits[v][0] for v in ("V1", "V2")], ignore_index=True)
    val_df = pd.concat([splits[v][1] for v in ("V1", "V2")], ignore_index=True)
    y_train, y_val = train_df[TARGET], val_df[TARGET]

    feature_sets = {
        "raw": lambda df: df[RAW_FEATURES].copy(),
        "engineered": engineer_features
    }
    trials = []
    for feature_name, transform in feature_sets.items():
        x_train, x_val = transform(train_df), transform(val_df)
        candidates = [
            ("Ridge", {"alpha": 1.0}, Ridge(alpha=1.0)),
            ("Ridge", {"alpha": 10.0}, Ridge(alpha=10.0)),
            ("RandomForest", {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
             RandomForestRegressor(n_estimators=200, max_depth=None, min_samples_leaf=1,
                                   random_state=21, n_jobs=-1)),
            ("RandomForest", {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 2},
             RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2,
                                   random_state=21, n_jobs=-1)),
            ("ExtraTrees", {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 1},
             ExtraTreesRegressor(n_estimators=200, max_depth=None, min_samples_leaf=1,
                                 random_state=21, n_jobs=-1)),
            ("ExtraTrees", {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 2},
             ExtraTreesRegressor(n_estimators=300, max_depth=12, min_samples_leaf=2,
                                 random_state=21, n_jobs=-1))
        ]
        for model_name, params, estimator in candidates:
            pipe = build_pipeline(estimator)
            pipe.fit(x_train, y_train)
            score = metrics(y_val, pipe.predict(x_val))
            row = {"model": model_name, "feature_set": feature_name, **params, **score}
            trials.append(row)
            log_mlflow(f"pooled_{model_name}_{feature_name}", params, score,
                       pipe, "V1+V2", feature_name)

    comparison = pd.DataFrame(trials).sort_values("RMSE")
    comparison.to_csv(output_dir / "validation_comparison.csv", index=False)
    best_row = comparison.iloc[0]
    best_name, best_features = best_row["model"], best_row["feature_set"]

    # Recreate selected estimator and fit on pooled training partition only.
    params = {k: best_row[k] for k in ("alpha", "n_estimators", "max_depth", "min_samples_leaf")
              if k in best_row.index and pd.notna(best_row[k])}
    if best_name == "Ridge":
        estimator = Ridge(alpha=float(params.get("alpha", 1.0)))
    elif best_name == "RandomForest":
        estimator = RandomForestRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=None if pd.isna(params.get("max_depth")) else int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=21, n_jobs=-1)
    else:
        estimator = ExtraTreesRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=None if pd.isna(params.get("max_depth")) else int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=21, n_jobs=-1)

    transform = feature_sets[best_features]
    final_pipeline = build_pipeline(estimator)
    final_pipeline.fit(transform(train_df), y_train)
    joblib.dump(final_pipeline, output_dir / "best_pipeline.joblib")

    metadata = {
        "model": best_name, "feature_set": best_features,
        "selected_by": "pooled validation RMSE",
        "validation_RMSE": float(best_row["RMSE"]),
        "parameters": {k: (None if pd.isna(v) else v) for k, v in params.items()},
        "input_features": list(transform(train_df).columns)
    }
    with open(output_dir / "model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    # Locked test evaluation by version and pooled. No test data used for selection.
    results = []
    pooled_test = pd.concat(
        [splits[v][2].assign(dataset_version=v) for v in ("V1", "V2")],
        ignore_index=True)
    for version in ("V1", "V2"):
        test_df = splits[version][2]
        x_test = transform(test_df)
        y_test = test_df[TARGET]
        # Ridge baseline uses the same pooled training records and raw inputs.
        baseline = build_pipeline(Ridge(alpha=1.0))
        baseline.fit(train_df[RAW_FEATURES], y_train)
        results.append({"dataset": version, "model": "Ridge baseline",
                        **metrics(y_test, baseline.predict(test_df[RAW_FEATURES]))})
        results.append({"dataset": version, "model": f"Selected {best_name}/{best_features}",
                        **metrics(y_test, final_pipeline.predict(x_test))})

    baseline = build_pipeline(Ridge(alpha=1.0))
    baseline.fit(train_df[RAW_FEATURES], y_train)
    results.append({"dataset": "Pooled", "model": "Ridge baseline",
                    **metrics(pooled_test[TARGET], baseline.predict(pooled_test[RAW_FEATURES]))})
    results.append({"dataset": "Pooled", "model": f"Selected {best_name}/{best_features}",
                    **metrics(pooled_test[TARGET], final_pipeline.predict(transform(pooled_test)))})
    pd.DataFrame(results).to_csv(output_dir / "locked_test_metrics.csv", index=False)

    try:
        import mlflow
        import mlflow.sklearn
        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns"))
        mlflow.sklearn.log_model(final_pipeline, artifact_path="selected_model",
                                 registered_model_name="IrrigationWaterRequirement")
    except Exception as exc:
        print(f"MLflow registry not available: {exc}")

    print("Selected model:", metadata)
    print(pd.DataFrame(results).to_string(index=False))
    return final_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    run_training(args.raw_dir, args.output_dir)
