"""Tests for the FastAPI deployment simulation."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from .app import EXPECTED_FEATURES, STATE, app
from .feature_builder import build_feature_frame
from .schemas import TrafficPredictionRequest


class DummyModel:
    feature_names_in_ = np.array(EXPECTED_FEATURES, dtype=object)
    n_features_in_ = len(EXPECTED_FEATURES)

    def predict(self, frame):
        assert frame.columns.tolist() == EXPECTED_FEATURES
        return np.array([2345.67])


def valid_payload() -> dict:
    return {
        "month": 6,
        "day_of_week": 2,
        "hour": 10,
        "is_holiday": False,
        "temp_celsius": 22.5,
        "rain_1h": 0.0,
        "snow_1h": 0.0,
        "clouds_all": 20.0,
        "weather": "clear",
    }


def test_feature_builder_contract():
    frame = build_feature_frame(TrafficPredictionRequest(**valid_payload()))
    assert frame.columns.tolist() == EXPECTED_FEATURES
    assert frame.shape == (1, 24)
    assert frame.loc[0, "weather_clear"] == 1
    assert frame.filter(like="weather_").drop(columns=["weather_condition_count"]).sum(axis=1).iloc[0] == 1


def test_root_and_health():
    with TestClient(app) as client:
        STATE.model = DummyModel()
        STATE.load_error = None
        root = client.get("/")
        assert root.status_code == 200
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True


def test_prediction():
    with TestClient(app) as client:
        STATE.model = DummyModel()
        STATE.load_error = None
        response = client.post("/predict/traffic-volume", json=valid_payload())
        assert response.status_code == 200
        body = response.json()
        assert body["predicted_traffic_volume"] == 2345.67
        assert body["feature_count"] == 24
        assert body["model_name"] == "random_forest_regressor"


def test_invalid_hour_is_rejected():
    payload = valid_payload()
    payload["hour"] = 24
    with TestClient(app) as client:
        STATE.model = DummyModel()
        response = client.post("/predict/traffic-volume", json=payload)
        assert response.status_code == 422


def test_inconsistent_rain_is_rejected():
    payload = valid_payload()
    payload["weather"] = "rain"
    payload["rain_1h"] = 0
    with TestClient(app) as client:
        STATE.model = DummyModel()
        response = client.post("/predict/traffic-volume", json=payload)
        assert response.status_code == 422
