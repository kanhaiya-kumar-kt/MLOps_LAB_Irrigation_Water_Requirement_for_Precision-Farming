import pandas as pd

RAW_FEATURES = [
    "field_area", "soil_moisture", "forecast_temperature",
    "forecast_rainfall", "wind_speed", "crop_stage",
    "irrigation_efficiency", "sandy_soil"
]
TARGET = "water_requirement_m3"

def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Shared feature transformation for training and inference."""
    x = frame[RAW_FEATURES].copy()
    x["moisture_deficit"] = 45.0 - x["soil_moisture"]
    x["heat_wind_index"] = (
        x["forecast_temperature"] * (1.0 + x["wind_speed"] / 30.0)
    )
    x["effective_rainfall"] = (
        x["forecast_rainfall"] * x["irrigation_efficiency"] / 100.0
    )
    x["area_stage_interaction"] = x["field_area"] * x["crop_stage"]
    return x
