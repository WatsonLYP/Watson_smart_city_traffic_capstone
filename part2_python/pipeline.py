"""Logged cleaning pipeline for the Metro Interstate Traffic Volume dataset."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import pandas as pd

LOGGER = logging.getLogger(__name__)
EXPECTED_COLUMNS: Final[list[str]] = [
    "holiday", "temp", "rain_1h", "snow_1h", "clouds_all",
    "weather_main", "weather_description", "date_time", "traffic_volume",
]
NUMERIC_COLUMNS: Final[list[str]] = [
    "temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"
]
DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
MAX_PLAUSIBLE_RAIN_1H_MM: Final[float] = 9000.0


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_paths() -> tuple[Path, Path, Path]:
    root = repository_root()
    return (
        root / "data" / "raw" / "Metro_Interstate_Traffic_Volume.csv",
        root / "data" / "processed" / "metro_traffic_cleaned.csv",
        root / "part2_python" / "logs" / "pipeline.log",
    )


def parse_arguments() -> argparse.Namespace:
    input_path, output_path, log_path = default_paths()
    parser = argparse.ArgumentParser(
        description="Clean and validate the Metro Interstate Traffic Volume dataset."
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--output", type=Path, default=output_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def configure_logging(log_file: Path, debug: bool = False) -> None:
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


def load_raw_data(input_path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(input_path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load raw CSV: %s", input_path, exc_info=True)
        raise
    LOGGER.info(
        "Loaded raw CSV from %s with %d rows and %d columns.",
        input_path, frame.shape[0], frame.shape[1]
    )
    return frame


def validate_schema(frame: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
    unexpected = [c for c in frame.columns if c not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if unexpected:
        raise ValueError(f"Unexpected columns found: {unexpected}")
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError("Columns are not in the expected order.")
    LOGGER.info("Schema validation passed for all %d expected columns.", len(EXPECTED_COLUMNS))


def coerce_numeric_columns(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    for column in NUMERIC_COLUMNS:
        before = cleaned[column].notna().sum()
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        introduced_nulls = before - cleaned[column].notna().sum()
        if introduced_nulls:
            raise ValueError(
                f"Column {column!r} contains {introduced_nulls} unparseable values."
            )
    LOGGER.info("Validated numerical data types for %d columns.", len(NUMERIC_COLUMNS))
    return cleaned


def parse_datetime(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    cleaned["date_time"] = pd.to_datetime(
        cleaned["date_time"], format=DATETIME_FORMAT, errors="coerce"
    )
    invalid_count = int(cleaned["date_time"].isna().sum())
    if invalid_count:
        raise ValueError(f"Found {invalid_count} invalid date_time values.")
    LOGGER.info("Parsed and validated %d date_time values.", len(cleaned))
    return cleaned


def remove_exact_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    count = int(frame.duplicated(keep="first").sum())
    cleaned = frame.drop_duplicates(keep="first").copy()
    if count:
        LOGGER.warning("Dropped %d exact duplicate rows; %d rows remain.", count, len(cleaned))
    else:
        LOGGER.info("No exact duplicate rows were found.")
    return cleaned


def standardise_categories(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = frame.copy()
    main_before = cleaned["weather_main"].astype("string")
    description_before = cleaned["weather_description"].astype("string")
    cleaned["weather_main"] = main_before.str.strip().str.title()
    cleaned["weather_description"] = description_before.str.strip().str.lower()
    main_changes = int((cleaned["weather_main"] != main_before).fillna(False).sum())
    description_changes = int(
        (cleaned["weather_description"] != description_before).fillna(False).sum()
    )
    if main_changes:
        LOGGER.warning("Standardised weather_main in %d rows.", main_changes)
    else:
        LOGGER.info("weather_main required no standardisation changes.")
    if description_changes:
        LOGGER.warning("Standardised weather_description in %d rows.", description_changes)
    else:
        LOGGER.info("weather_description required no standardisation changes.")
    null_holidays = int(cleaned["holiday"].isna().sum())
    cleaned["holiday"] = (
        cleaned["holiday"].fillna("Non-Holiday").astype("string").str.strip()
    )
    # Modification of source values must be logged at WARNING level.
    if null_holidays:
        LOGGER.warning(
            "Encoded %d null holiday values as Non-Holiday according to the source convention.",
            null_holidays,
        )
    else:
        LOGGER.info("No null holiday values required encoding.")
    return cleaned


def monthly_median_impute(
    frame: pd.DataFrame, column: str, invalid_mask: pd.Series, reason: str
) -> pd.DataFrame:
    cleaned = frame.copy()
    affected_count = int(invalid_mask.sum())
    if affected_count == 0:
        LOGGER.info("No values required imputation in %s.", column)
        return cleaned
    valid_values = cleaned[column].mask(invalid_mask)
    months = cleaned["date_time"].dt.month
    monthly_medians = valid_values.groupby(months).median()
    replacements = months.map(monthly_medians)
    global_median = float(valid_values.median())
    replacements = replacements.fillna(global_median)
    cleaned.loc[invalid_mask, column] = replacements.loc[invalid_mask]
    LOGGER.warning(
        "Imputed %d values in %s using valid monthly medians (%s). "
        "Global fallback median: %.4f.",
        affected_count, column, reason, global_median
    )
    LOGGER.debug("Monthly medians for %s: %s", column, monthly_medians.to_dict())
    return cleaned


def clean_invalid_measurements(frame: pd.DataFrame) -> pd.DataFrame:
    cleaned = monthly_median_impute(
        frame, "temp", frame["temp"] <= 0, "temperature at or below 0 Kelvin"
    )
    rain_invalid = (cleaned["rain_1h"] < 0) | (
        cleaned["rain_1h"] > MAX_PLAUSIBLE_RAIN_1H_MM
    )
    cleaned = monthly_median_impute(
        cleaned, "rain_1h", rain_invalid,
        f"rainfall below 0 or above {MAX_PLAUSIBLE_RAIN_1H_MM:g} mm"
    )
    cleaned = monthly_median_impute(
        cleaned, "snow_1h", cleaned["snow_1h"] < 0, "negative snowfall"
    )
    invalid_clouds = ~cleaned["clouds_all"].between(0, 100, inclusive="both")
    cleaned = monthly_median_impute(
        cleaned, "clouds_all", invalid_clouds, "cloud percentage outside 0-100"
    )
    negative_traffic = cleaned["traffic_volume"] < 0
    if negative_traffic.any():
        count = int(negative_traffic.sum())
        LOGGER.error("Found %d negative traffic-volume values.", count)
        raise ValueError("Negative traffic-volume values cannot be imputed safely.")
    return cleaned


def validate_cleaned_data(frame: pd.DataFrame) -> None:
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError("Cleaned output schema does not match the source schema.")
    checks = {
        "Exact duplicates remain after cleaning.": frame.duplicated().any(),
        "Missing date_time values remain after cleaning.": frame["date_time"].isna().any(),
        "Non-positive Kelvin values remain after cleaning.": (frame["temp"] <= 0).any(),
        "Invalid rain_1h values remain after cleaning.": (
            (frame["rain_1h"] < 0)
            | (frame["rain_1h"] > MAX_PLAUSIBLE_RAIN_1H_MM)
        ).any(),
        "Negative snow_1h values remain after cleaning.": (frame["snow_1h"] < 0).any(),
        "Invalid clouds_all values remain after cleaning.": (
            ~frame["clouds_all"].between(0, 100, inclusive="both")
        ).any(),
    }
    for message, failed in checks.items():
        if failed:
            raise ValueError(message)
    LOGGER.info(
        "Post-cleaning validation passed with %d rows and %d columns.",
        frame.shape[0], frame.shape[1]
    )


def save_cleaned_data(frame: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_frame = frame.copy()
    output_frame["date_time"] = output_frame["date_time"].dt.strftime(DATETIME_FORMAT)
    output_frame.to_csv(output_path, index=False)
    LOGGER.info(
        "Saved cleaned dataset to %s with %d rows and %d columns.",
        output_path, output_frame.shape[0], output_frame.shape[1]
    )


def run_pipeline(input_path: Path, output_path: Path) -> pd.DataFrame:
    frame = load_raw_data(input_path)
    validate_schema(frame)
    frame = coerce_numeric_columns(frame)
    frame = parse_datetime(frame)
    frame = remove_exact_duplicates(frame)
    frame = standardise_categories(frame)
    frame = clean_invalid_measurements(frame)
    validate_cleaned_data(frame)
    save_cleaned_data(frame, output_path)
    return frame


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting Part 2 traffic-data pipeline.")
    try:
        run_pipeline(args.input, args.output)
    except (OSError, ValueError, pd.errors.ParserError):
        LOGGER.error("Pipeline failed and no valid output was produced.", exc_info=True)
        return 1
    LOGGER.info("Pipeline completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
