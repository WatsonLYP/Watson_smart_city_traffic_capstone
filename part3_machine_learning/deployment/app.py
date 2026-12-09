"""FastAPI deployment simulation for traffic-volume prediction."""
from __future__ import annotations

import logging
import os
import warnings
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, HTTPException, status
from sklearn.exceptions import InconsistentVersionWarning

from .feature_builder import EXPECTED_FEATURES, build_feature_frame, validate_model_contract
from .schemas import (
    HealthResponse,
    ModelInfoResponse,
    TrafficPredictionRequest,
    TrafficPredictionResponse,
)

LOGGER = logging.getLogger(__name__)
MODEL_NAME = "random_forest_regressor"
MODEL_VERSION = "1.0.0"
TRAINING_SKLEARN_VERSION = "1.7.2"
TARGET = "traffic_volume"
LIMITATION = (
    "Historical single-corridor model; not real-time traffic information, route "
    "navigation, or a guarantee of future traffic conditions."
)


def part3_root() -> Path:
    script = Path(__file__).resolve()
    root = script.parents[1]
    if root.name != "part3_machine_learning":
        raise RuntimeError(
            "app.py must be located in part3_machine_learning/deployment/. "
            f"Resolved location: {script}"
        )
    return root


def configure_logging() -> None:
    log_path = part3_root() / "logs" / "deployment_api.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in (logging.StreamHandler(), logging.FileHandler(log_path, mode="a", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


class ModelState:
    model: Any | None = None
    metrics: dict[str, float | int] = {}
    load_error: str | None = None


STATE = ModelState()


def model_path() -> Path:
    configured = os.getenv("TRAFFIC_MODEL_PATH")
    return Path(configured).expanduser().resolve() if configured else (
        part3_root() / "models" / "random_forest_regressor.joblib"
    ).resolve()


def load_metrics() -> dict[str, float | int]:
    path = part3_root() / "metrics" / "regression_metrics.csv"
    if not path.is_file():
        LOGGER.warning("Regression metrics file not found: %s", path)
        return {}
    frame = pd.read_csv(path)
    row = frame.loc[frame["model"].eq(MODEL_NAME)]
    if row.empty:
        LOGGER.warning("Metrics for %s were not found in %s", MODEL_NAME, path)
        return {}
    values = row.iloc[0].to_dict()
    return {
        str(key): int(value) if key.endswith("_rows") else float(value)
        for key, value in values.items() if key != "model"
    }


def load_model() -> None:
    path = model_path()
    STATE.model = None
    STATE.load_error = None
    if not path.is_file():
        STATE.load_error = f"Model file not found: {path}"
        LOGGER.error(STATE.load_error)
        return
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", InconsistentVersionWarning)
            model = joblib.load(path)
        for warning in caught:
            LOGGER.warning("Model load warning: %s", warning.message)
        feature_names = getattr(model, "feature_names_in_", None)
        if feature_names is None:
            raise ValueError("Saved model does not expose feature_names_in_")
        validate_model_contract(feature_names)
        if int(getattr(model, "n_features_in_", -1)) != len(EXPECTED_FEATURES):
            raise ValueError("Saved model does not expect exactly 24 features")
        STATE.model = model
        STATE.metrics = load_metrics()
        if sklearn.__version__ != TRAINING_SKLEARN_VERSION:
            LOGGER.warning(
                "Serving scikit-learn version %s differs from training version %s.",
                sklearn.__version__, TRAINING_SKLEARN_VERSION,
            )
        LOGGER.info("Loaded trusted local model from %s", path)
    except (OSError, ValueError, TypeError, ImportError) as exc:
        STATE.load_error = str(exc)
        LOGGER.error("Unable to load model from %s", path, exc_info=True)


@asynccontextmanager
async def lifespan(_: FastAPI):
    configure_logging()
    load_model()
    yield
    LOGGER.info("Traffic prediction API stopped.")


app = FastAPI(
    title="Smart City Traffic Volume API",
    version=MODEL_VERSION,
    description=(
        "Deployment simulation serving a saved Random Forest traffic-volume model "
        "for one westbound I-94 corridor."
    ),
    lifespan=lifespan,
)


@app.get("/", tags=["service"])
def root() -> dict[str, str]:
    return {
        "service": "Smart City Traffic Volume API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["service"])
def health() -> HealthResponse:
    loaded = STATE.model is not None
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        model_path=str(model_path()),
        serving_sklearn_version=sklearn.__version__,
        training_sklearn_version=TRAINING_SKLEARN_VERSION,
        version_match=sklearn.__version__ == TRAINING_SKLEARN_VERSION,
    )


@app.get("/model-info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    if STATE.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=STATE.load_error or "Model is not loaded",
        )
    return ModelInfoResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        target=TARGET,
        feature_count=len(EXPECTED_FEATURES),
        feature_names=EXPECTED_FEATURES,
        training_sklearn_version=TRAINING_SKLEARN_VERSION,
        serving_sklearn_version=sklearn.__version__,
        version_match=sklearn.__version__ == TRAINING_SKLEARN_VERSION,
        metrics=STATE.metrics,
        limitation=LIMITATION,
    )


@app.post(
    "/predict/traffic-volume",
    response_model=TrafficPredictionResponse,
    tags=["prediction"],
)
def predict_traffic_volume(payload: TrafficPredictionRequest) -> TrafficPredictionResponse:
    if STATE.model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=STATE.load_error or "Model is not loaded",
        )
    try:
        features = build_feature_frame(payload)
        prediction = float(STATE.model.predict(features)[0])
    except (ValueError, TypeError, KeyError) as exc:
        LOGGER.error("Prediction failed.", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction could not be generated.",
        ) from exc
    prediction = max(0.0, prediction)
    LOGGER.info(
        "Generated traffic-volume prediction for month=%d day_of_week=%d hour=%d weather=%s.",
        payload.month, payload.day_of_week, payload.hour, payload.weather,
    )
    return TrafficPredictionResponse(
        predicted_traffic_volume=round(prediction, 2),
        predicted_at_utc=datetime.now(timezone.utc),
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        feature_count=len(EXPECTED_FEATURES),
        interpretation=LIMITATION,
    )
