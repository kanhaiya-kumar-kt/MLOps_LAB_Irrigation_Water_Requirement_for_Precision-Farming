import argparse
from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = [
    "field_area", "soil_moisture", "forecast_temperature",
    "forecast_rainfall", "wind_speed", "crop_stage",
    "irrigation_efficiency", "sandy_soil"
]

def generate_dataset(n: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Independent normalized draws a-h.
    a, b, c, d, e, f, g = [rng.uniform(0, 1, n) for _ in range(7)]
    h = rng.binomial(1, 0.5, n)

    if version.upper() == "V2":
        # Dry-spell distribution shifts: drier soil/less rain, hotter/windier.
        b = rng.uniform(0, 0.75, n)
        c = rng.uniform(0.25, 1, n)
        d = rng.uniform(0, 0.75, n)
        e = rng.uniform(0.25, 1, n)

    # Map normalized variables to physical units.
    field_area = 0.5 + 4.5 * a
    soil_moisture = 10 + 35 * b
    forecast_temperature = 20 + 24 * c
    forecast_rainfall = 35 * d
    wind_speed = 30 * e

    # Crop stage is an integer index; recompute its normalized value.
    crop_stage = np.rint(1 + 4 * f).astype(int)
    f = (crop_stage - 1) / 4.0

    irrigation_efficiency = 45 + 50 * g
    sandy_soil = h.astype(int)

    # Recompute normalized values from the stored physical values.
    a = (field_area - 0.5) / 4.5
    b = (soil_moisture - 10) / 35
    c = (forecast_temperature - 20) / 24
    d = forecast_rainfall / 35
    e = wind_speed / 30
    g = (irrigation_efficiency - 45) / 50
    h = sandy_soil.astype(float)

    mean_response = 10 + (0.5 + 4.5 * a) * (
        12 + 20 * (1 - b) + 18 * c + 10 * e + 15 * f + 12 * h - 20 * d
    ) / (0.45 + 0.5 * g)

    noise = rng.normal(0, 12, n)
    y = np.maximum(0, mean_response + noise)

    df = pd.DataFrame({
        "record_id": [f"{version.lower()}_{i:04d}" for i in range(n)],
        "field_area": field_area,
        "soil_moisture": soil_moisture,
        "forecast_temperature": forecast_temperature,
        "forecast_rainfall": forecast_rainfall,
        "wind_speed": wind_speed,
        "crop_stage": crop_stage,
        "irrigation_efficiency": irrigation_efficiency,
        "sandy_soil": sandy_soil,
        "water_requirement_m3": y
    })
    return df

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    generate_dataset(800, 42, "V1").to_csv(out / "irrigation_v1.csv", index=False)
    generate_dataset(400, 43, "V2").to_csv(out / "irrigation_v2.csv", index=False)
    print(f"Generated V1 and V2 in {out}")

if __name__ == "__main__":
    main()
