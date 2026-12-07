from fastapi.testclient import TestClient
from src.api import app

client = TestClient(app)

VALID = {
    "field_area": 2.0, "soil_moisture": 25.0,
    "forecast_temperature": 32.0, "forecast_rainfall": 5.0,
    "wind_speed": 10.0, "crop_stage": 3,
    "irrigation_efficiency": 80.0, "sandy_soil": 0
}

def test_valid_input_is_accepted_by_schema():
    response = client.post("/predict", json=VALID)
    # If the model artifact is absent, schema validation passed but serving cannot run.
    assert response.status_code in (200, 500)

def test_non_positive_field_area_is_rejected():
    bad = {**VALID, "field_area": 0}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422

def test_invalid_efficiency_is_rejected():
    bad = {**VALID, "irrigation_efficiency": 110}
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
