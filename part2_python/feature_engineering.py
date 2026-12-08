"""Feature engineering for the Smart City Traffic Intelligence capstone.

Reads the cleaned record-level CSV produced by ``pipeline.py``, consolidates
weather records to one row per timestamp, creates time and weather features,
scales continuous variables, creates a quartile-based congestion target, and
writes an ML-ready CSV.

Run from the repository root:
    python part2_python/feature_engineering.py

Debug mode:
    python part2_python/feature_engineering.py --debug
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS: Final[list[str]] = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume",
]

LOW_VISIBILITY_WEATHER: Final[set[str]] = {"Fog", "Mist", "Haze", "Smoke"}
SEVERE_WEATHER: Final[set[str]] = {
    "Thunderstorm",
    "Squall",
    "Snow",
    "Fog",
}
CONGESTION_LABELS: Final[list[str]] = ["Low", "Medium", "High", "Severe"]
DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"


def repository_root() -> Path:
    """Return the repository root based on this script's location."""
    return Path(__file__).resolve().parents[1]


def default_paths() -> tuple[Path, Path, Path]:
    """Return the default cleaned-input, feature-output, and log paths."""
    root = repository_root()
    return (
        root / "data" / "processed" / "metro_traffic_cleaned.csv",
        root / "data" / "processed" / "metro_traffic_features.csv",
        root / "part2_python" / "logs" / "feature_engineering.log",
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line options."""
    input_path, output_path, log_path = default_paths()
    parser = argparse.ArgumentParser(
        description="Create timestamp-level ML-ready traffic features."
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--output", type=Path, default=output_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Include DEBUG-level intermediate values in the log.",
    )
    return parser.parse_args()


def configure_logging(log_file: Path, debug: bool = False) -> None:
    """Configure console and file logging for this entry-point script."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    LOGGER.setLevel(level)
    LOGGER.handlers.clear()
    LOGGER.propagate = False

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    LOGGER.addHandler(console_handler)
    LOGGER.addHandler(file_handler)


def load_cleaned_data(input_path: Path) -> pd.DataFrame:
    """Load and validate the cleaned record-level dataset."""
    try:
        frame = pd.read_csv(input_path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load cleaned CSV: %s", input_path, exc_info=True)
        raise

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing required columns: {missing}")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["date_time"] = pd.to_datetime(
        frame["date_time"], format=DATETIME_FORMAT, errors="coerce"
    )
    invalid_datetimes = int(frame["date_time"].isna().sum())
    if invalid_datetimes:
        raise ValueError(
            f"Cleaned dataset contains {invalid_datetimes} invalid date_time values."
        )

    LOGGER.info(
        "Feature engineering input shape: %d rows and %d columns.",
        frame.shape[0],
        frame.shape[1],
    )
    return frame


def create_complete_holiday_labels(frame: pd.DataFrame) -> pd.Series:
    """Propagate a holiday label from its source record to the full date."""
    traffic_date = frame["date_time"].dt.normalize()
    holiday_rows = frame.loc[
        frame["holiday"].ne("Non-Holiday"), ["date_time", "holiday"]
    ].copy()
    holiday_rows["traffic_date"] = holiday_rows["date_time"].dt.normalize()

    holiday_per_date = (
        holiday_rows.groupby("traffic_date", observed=True)["holiday"].first()
    )
    complete_labels = traffic_date.map(holiday_per_date).fillna("Non-Holiday")

    source_holiday_rows = int(frame["holiday"].ne("Non-Holiday").sum())
    derived_holiday_rows = int(complete_labels.ne("Non-Holiday").sum())
    LOGGER.info(
        "Derived complete holiday-date labels from %d source holiday rows; "
        "%d weather records occur on labelled holiday dates.",
        source_holiday_rows,
        derived_holiday_rows,
    )
    return complete_labels.astype("string")


def consolidate_to_timestamp_level(frame: pd.DataFrame) -> pd.DataFrame:
    """Create one observation per timestamp with multi-label weather indicators."""
    working = frame.copy()
    working["holiday_complete"] = create_complete_holiday_labels(working)

    traffic_consistency = working.groupby("date_time")["traffic_volume"].nunique()
    inconsistent_targets = int((traffic_consistency > 1).sum())
    if inconsistent_targets:
        raise ValueError(
            f"Found {inconsistent_targets} timestamps with conflicting traffic targets."
        )

    weather_indicators = pd.crosstab(
        working["date_time"], working["weather_main"]
    ).gt(0).astype("int8")
    weather_indicators.columns = [
        f"weather_{str(column).strip().lower().replace(' ', '_')}"
        for column in weather_indicators.columns
    ]

    timestamp_frame = (
        working.groupby("date_time", as_index=False, observed=True)
        .agg(
            holiday=("holiday_complete", "first"),
            temp=("temp", "mean"),
            rain_1h=("rain_1h", "mean"),
            snow_1h=("snow_1h", "mean"),
            clouds_all=("clouds_all", "mean"),
            traffic_volume=("traffic_volume", "first"),
        )
        .merge(weather_indicators, on="date_time", how="left", validate="one_to_one")
        .sort_values("date_time", kind="stable")
        .reset_index(drop=True)
    )

    LOGGER.info(
        "Consolidated %d weather records into %d unique timestamp observations.",
        len(frame),
        len(timestamp_frame),
    )
    LOGGER.info(
        "Created %d binary weather-category columns.",
        len(weather_indicators.columns),
    )
    LOGGER.debug("Weather indicator columns: %s", list(weather_indicators.columns))
    return timestamp_frame


def add_time_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, weekend, and cyclical time features."""
    engineered = frame.copy()
    engineered["year"] = engineered["date_time"].dt.year.astype("int16")
    engineered["month"] = engineered["date_time"].dt.month.astype("int8")
    engineered["day"] = engineered["date_time"].dt.day.astype("int8")
    engineered["hour"] = engineered["date_time"].dt.hour.astype("int8")
    engineered["day_of_week"] = engineered["date_time"].dt.dayofweek.astype("int8")
    engineered["is_weekend"] = engineered["day_of_week"].isin([5, 6]).astype("int8")
    engineered["is_holiday"] = engineered["holiday"].ne("Non-Holiday").astype("int8")

    engineered["hour_sin"] = np.sin(2 * np.pi * engineered["hour"] / 24)
    engineered["hour_cos"] = np.cos(2 * np.pi * engineered["hour"] / 24)
    engineered["day_of_week_sin"] = np.sin(
        2 * np.pi * engineered["day_of_week"] / 7
    )
    engineered["day_of_week_cos"] = np.cos(
        2 * np.pi * engineered["day_of_week"] / 7
    )

    LOGGER.info(
        "Created calendar, weekend, holiday, and cyclical hour/day-of-week features."
    )
    return engineered


def add_weather_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add derived weather severity and temperature features."""
    engineered = frame.copy()
    weather_columns = [column for column in engineered if column.startswith("weather_")]

    low_visibility_columns = [
        f"weather_{condition.lower().replace(' ', '_')}"
        for condition in LOW_VISIBILITY_WEATHER
        if f"weather_{condition.lower().replace(' ', '_')}" in weather_columns
    ]
    severe_columns = [
        f"weather_{condition.lower().replace(' ', '_')}"
        for condition in SEVERE_WEATHER
        if f"weather_{condition.lower().replace(' ', '_')}" in weather_columns
    ]

    engineered["is_low_visibility"] = (
        engineered[low_visibility_columns].max(axis=1).astype("int8")
        if low_visibility_columns
        else 0
    )
    engineered["is_severe_weather"] = (
        engineered[severe_columns].max(axis=1).astype("int8")
        if severe_columns
        else 0
    )
    engineered["weather_condition_count"] = (
        engineered[weather_columns].sum(axis=1).astype("int8")
    )
    engineered["temp_celsius"] = engineered["temp"] - 273.15
    engineered["has_precipitation"] = (
        (engineered["rain_1h"] > 0) | (engineered["snow_1h"] > 0)
    ).astype("int8")

    LOGGER.info(
        "Created low-visibility, severe-weather, precipitation, condition-count, "
        "and Celsius features."
    )
    LOGGER.debug("Low-visibility columns used: %s", low_visibility_columns)
    LOGGER.debug("Severe-weather columns used: %s", severe_columns)
    return engineered


def min_max_scale(values: pd.Series) -> tuple[pd.Series, float, float]:
    """Scale a numerical Series to the inclusive range 0–1 with NumPy."""
    numeric_values = values.to_numpy(dtype="float64")
    minimum = float(np.nanmin(numeric_values))
    maximum = float(np.nanmax(numeric_values))
    value_range = maximum - minimum
    if np.isclose(value_range, 0.0):
        scaled = np.zeros_like(numeric_values, dtype="float64")
    else:
        scaled = (numeric_values - minimum) / value_range
    return pd.Series(scaled, index=values.index), minimum, maximum


def add_scaled_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add dataset-level min-max versions of continuous predictor variables."""
    engineered = frame.copy()
    columns_to_scale = [
        "temp_celsius",
        "rain_1h",
        "snow_1h",
        "clouds_all",
    ]

    for column in columns_to_scale:
        scaled, minimum, maximum = min_max_scale(engineered[column])
        engineered[f"{column}_scaled"] = scaled
        LOGGER.debug(
            "Min-max scaling parameters for %s: minimum=%.6f, maximum=%.6f.",
            column,
            minimum,
            maximum,
        )

    LOGGER.info(
        "Created min-max scaled versions of %d continuous predictor variables.",
        len(columns_to_scale),
    )
    return engineered


def add_congestion_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the required quartile-based congestion category target."""
    engineered = frame.copy()
    q1, q2, q3 = engineered["traffic_volume"].quantile([0.25, 0.50, 0.75]).to_numpy()

    conditions = [
        engineered["traffic_volume"] <= q1,
        engineered["traffic_volume"] <= q2,
        engineered["traffic_volume"] <= q3,
    ]
    engineered["congestion_category"] = np.select(
        conditions,
        CONGESTION_LABELS[:3],
        default=CONGESTION_LABELS[3],
    )
    engineered["congestion_category"] = pd.Categorical(
        engineered["congestion_category"],
        categories=CONGESTION_LABELS,
        ordered=True,
    )

    LOGGER.info(
        "Created quartile-based congestion_category with Low, Medium, High, "
        "and Severe levels."
    )
    LOGGER.debug(
        "Traffic-volume quartile thresholds: q1=%.4f, q2=%.4f, q3=%.4f.",
        q1,
        q2,
        q3,
    )
    LOGGER.debug(
        "Congestion-category counts: %s",
        engineered["congestion_category"].value_counts(sort=False).to_dict(),
    )
    return engineered


def validate_features(frame: pd.DataFrame) -> None:
    """Validate key invariants in the ML-ready feature dataset."""
    if frame["date_time"].duplicated().any():
        raise ValueError("Duplicate timestamps remain in the feature dataset.")

    required_features = {
        "hour",
        "day_of_week",
        "is_weekend",
        "hour_sin",
        "hour_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "is_holiday",
        "is_low_visibility",
        "is_severe_weather",
        "temp_celsius_scaled",
        "clouds_all_scaled",
        "congestion_category",
    }
    missing = sorted(required_features.difference(frame.columns))
    if missing:
        raise ValueError(f"Required engineered features are missing: {missing}")

    scaled_columns = [column for column in frame if column.endswith("_scaled")]
    for column in scaled_columns:
        if not frame[column].between(0, 1, inclusive="both").all():
            raise ValueError(f"Scaled feature {column!r} contains values outside 0–1.")

    if frame["congestion_category"].isna().any():
        raise ValueError("Missing congestion-category targets were created.")

    LOGGER.info(
        "Feature validation passed for %d rows and %d columns.",
        frame.shape[0],
        frame.shape[1],
    )


def save_features(frame: pd.DataFrame, output_path: Path) -> None:
    """Write the ML-ready dataset to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame = frame.copy()
    output_frame["date_time"] = output_frame["date_time"].dt.strftime(DATETIME_FORMAT)
    output_frame.to_csv(output_path, index=False)
    LOGGER.info(
        "Saved ML-ready feature dataset to %s with %d rows and %d columns.",
        output_path,
        output_frame.shape[0],
        output_frame.shape[1],
    )


def engineer_features(input_path: Path, output_path: Path) -> pd.DataFrame:
    """Run the complete feature-engineering workflow."""
    frame = load_cleaned_data(input_path)
    frame = consolidate_to_timestamp_level(frame)
    frame = add_time_features(frame)
    frame = add_weather_features(frame)
    frame = add_scaled_features(frame)
    frame = add_congestion_target(frame)

    LOGGER.info(
        "Feature engineering output shape: %d rows and %d columns.",
        frame.shape[0],
        frame.shape[1],
    )
    validate_features(frame)
    save_features(frame, output_path)
    return frame


def main() -> int:
    """Configure logging, execute feature engineering, and return an exit code."""
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting Part 2 feature engineering.")

    try:
        engineer_features(args.input, args.output)
    except (OSError, ValueError, pd.errors.ParserError):
        LOGGER.error(
            "Feature engineering failed and no valid output was produced.",
            exc_info=True,
        )
        return 1

    LOGGER.info("Feature engineering completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
