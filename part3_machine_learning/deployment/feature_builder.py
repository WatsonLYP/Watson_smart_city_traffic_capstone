"""Transform API inputs into the exact 24-feature regression contract."""
from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from .schemas import TrafficPredictionRequest

EXPECTED_FEATURES = [
    "month", "is_weekend", "is_holiday", "hour_sin", "hour_cos",
    "day_of_week_sin", "day_of_week_cos", "temp_celsius", "rain_1h",
    "snow_1h", "clouds_all", "has_precipitation",
    "weather_condition_count", "weather_clear", "weather_clouds",
    "weather_drizzle", "weather_fog", "weather_haze", "weather_mist",
    "weather_rain", "weather_smoke", "weather_snow", "weather_squall",
    "weather_thunderstorm",
]

WEATHER_FEATURES = [name for name in EXPECTED_FEATURES if name.startswith("weather_") and name != "weather_condition_count"]


def validate_model_contract(feature_names: Sequence[str]) -> None:
    actual = [str(name) for name in feature_names]
    if actual != EXPECTED_FEATURES:
        missing = [name for name in EXPECTED_FEATURES if name not in actual]
        unexpected = [name for name in actual if name not in EXPECTED_FEATURES]
        raise ValueError(
            "Saved model feature contract does not match the deployment contract. "
            f"Missing={missing}; unexpected={unexpected}; actual_order={actual}"
        )


def build_feature_frame(payload: TrafficPredictionRequest) -> pd.DataFrame:
    hour_angle = 2 * math.pi * payload.hour / 24
    day_angle = 2 * math.pi * payload.day_of_week / 7
    weather_column = f"weather_{payload.weather}"

    values: dict[str, float | int] = {
        "month": payload.month,
        "is_weekend": int(payload.day_of_week >= 5),
        "is_holiday": int(payload.is_holiday),
        "hour_sin": math.sin(hour_angle),
        "hour_cos": math.cos(hour_angle),
        "day_of_week_sin": math.sin(day_angle),
        "day_of_week_cos": math.cos(day_angle),
        "temp_celsius": payload.temp_celsius,
        "rain_1h": payload.rain_1h,
        "snow_1h": payload.snow_1h,
        "clouds_all": payload.clouds_all,
        "has_precipitation": int(payload.rain_1h > 0 or payload.snow_1h > 0),
        "weather_condition_count": 1,
    }
    for feature in WEATHER_FEATURES:
        values[feature] = int(feature == weather_column)

    frame = pd.DataFrame([[values[name] for name in EXPECTED_FEATURES]], columns=EXPECTED_FEATURES)
    if frame.isna().any().any():
        raise ValueError("Engineered feature frame contains missing values")
    return frame
