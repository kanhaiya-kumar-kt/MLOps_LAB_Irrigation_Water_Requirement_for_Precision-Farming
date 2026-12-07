from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
try:
    from .features import engineer_features
except ImportError:
    from features import engineer_features

MODEL_PATH = Path("artifacts/best_pipeline.joblib")
app = FastAPI(title="Precision Irrigation Prediction API", version="1.0")

class IrrigationRequest(BaseModel):
    field_area: float = Field(gt=0, le=5)
    soil_moisture: float = Field(ge=10, le=45)
    forecast_temperature: float = Field(ge=20, le=44)
    forecast_rainfall: float = Field(ge=0, le=35)
    wind_speed: float = Field(ge=0, le=30)
    crop_stage: int = Field(ge=1, le=5)
    irrigation_efficiency: float = Field(ge=45, le=95)
    sandy_soil: int = Field(ge=0, le=1)

    @field_validator("sandy_soil")
    @classmethod
    def binary_soil(cls, value):
        if value not in (0, 1):
            raise ValueError("sandy_soil must be 0 or 1")
        return value

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run training first.")
    return joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    return {"status": "healthy", "model_available": MODEL_PATH.exists()}

@app.post("/predict")
def predict(request: IrrigationRequest):
    try:
        model = load_model()
        row = pd.DataFrame([request.model_dump()])
        prediction = float(model.predict(engineer_features(row))[0])
        return {"estimated_water_requirement_m3": round(max(0.0, prediction), 3),
                "unit": "cubic metres"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
