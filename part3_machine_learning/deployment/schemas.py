"""Pydantic request and response schemas for the traffic prediction API."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

WeatherLabel = Literal[
    "clear", "clouds", "drizzle", "fog", "haze", "mist", "rain",
    "smoke", "snow", "squall", "thunderstorm",
]


class TrafficPredictionRequest(BaseModel):
    """Human-readable inputs from which the 24 model features are derived."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        },
    )

    month: int = Field(ge=1, le=12, description="Calendar month, 1 to 12.")
    day_of_week: int = Field(
        ge=0, le=6,
        description="Day of week using Monday=0 and Sunday=6.",
    )
    hour: int = Field(ge=0, le=23, description="Hour of day, 0 to 23.")
    is_holiday: bool = Field(description="Whether the observation is a US federal holiday.")
    temp_celsius: float = Field(ge=-60, le=60)
    rain_1h: float = Field(default=0.0, ge=0, le=1000)
    snow_1h: float = Field(default=0.0, ge=0, le=1000)
    clouds_all: float = Field(ge=0, le=100, description="Cloud cover percentage.")
    weather: WeatherLabel

    @model_validator(mode="after")
    def validate_weather_consistency(self) -> "TrafficPredictionRequest":
        if self.weather == "rain" and self.rain_1h <= 0:
            raise ValueError("weather='rain' requires rain_1h greater than 0")
        if self.weather == "snow" and self.snow_1h <= 0:
            raise ValueError("weather='snow' requires snow_1h greater than 0")
        return self


class HealthResponse(BaseModel):
    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_path: str
    serving_sklearn_version: str
    training_sklearn_version: str
    version_match: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    model_version: str
    target: str
    feature_count: int
    feature_names: list[str]
    training_sklearn_version: str
    serving_sklearn_version: str
    version_match: bool
    metrics: dict[str, float | int]
    limitation: str


class TrafficPredictionResponse(BaseModel):
    predicted_traffic_volume: float
    predicted_at_utc: datetime
    model_name: str
    model_version: str
    feature_count: int
    interpretation: str
