"""Prepare the shared Part 3 modelling dataset and proxy risk label.

This script reads the timestamp-level feature dataset created in Part 2,
validates its schema and congestion categories, creates the capstone's proxy
high-risk classification label, makes a chronological train/test split, and
writes a machine-readable feature manifest.

The ``high_risk`` field is a synthetic proxy for demonstrating a
classification workflow. It is not an observed accident outcome and must not
be described or deployed as an actual accident prediction.

Run from the repository root:
    python part3_machine_learning/src/data/prepare_model_data.py

Debug mode:
    python part3_machine_learning/src/data/prepare_model_data.py --debug
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
CONGESTION_LABELS: Final[list[str]] = ["Low", "Medium", "High", "Severe"]
HIGH_CONGESTION_LABELS: Final[set[str]] = {"High", "Severe"}

REQUIRED_COLUMNS: Final[set[str]] = {
    "date_time",
    "traffic_volume",
    "congestion_category",
    "month",
    "is_weekend",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "is_low_visibility",
    "is_severe_weather",
    "weather_condition_count",
    "has_precipitation",
}

BASE_PREDICTORS: Final[list[str]] = [
    "month",
    "is_weekend",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "has_precipitation",
    "weather_condition_count",
]

LEAKAGE_EXCLUSIONS: Final[list[str]] = [
    "traffic_volume",
    "congestion_category",
    "high_risk",
    "is_low_visibility",
    "is_severe_weather",
    "temp_celsius_scaled",
    "rain_1h_scaled",
    "snow_1h_scaled",
    "clouds_all_scaled",
]

PROXY_LABEL_DESCRIPTION: Final[str] = (
    "high_risk = 1 when congestion_category is High or Severe and either "
    "is_severe_weather = 1 or is_low_visibility = 1; otherwise 0. This is a "
    "synthetic proxy for classification demonstration, not an observed accident outcome."
)


def repository_root() -> Path:
    """Return the repository root from part3_machine_learning/src/data/."""
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, Path, Path, Path, Path, Path]:
    """Return the default input, outputs, manifest, and log paths."""
    root = repository_root()
    data_dir = root / "part3_machine_learning" / "data"
    return (
        root / "data" / "processed" / "metro_traffic_features.csv",
        data_dir / "model_data.csv",
        data_dir / "train_data.csv",
        data_dir / "test_data.csv",
        data_dir / "feature_manifest.json",
        root / "part3_machine_learning" / "logs" / "data_preparation.log",
    )


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    input_path, model_path, train_path, test_path, manifest_path, log_path = (
        default_paths()
    )
    parser = argparse.ArgumentParser(
        description="Prepare chronological Part 3 modelling data and proxy labels."
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--model-output", type=Path, default=model_path)
    parser.add_argument("--train-output", type=Path, default=train_path)
    parser.add_argument("--test-output", type=Path, default=test_path)
    parser.add_argument("--manifest-output", type=Path, default=manifest_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument(
        "--test-fraction",
        type=float,
        default=0.20,
        help="Fraction of latest observations reserved for testing (default: 0.20).",
    )
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def safe_path(path: Path) -> str:
    """Return a repository-relative path for portable, privacy-safe logs."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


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


def sha256_file(path: Path) -> str:
    """Return a SHA-256 digest for input-data provenance."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_feature_data(input_path: Path) -> pd.DataFrame:
    """Load, validate, and chronologically sort the Part 2 feature data."""
    try:
        frame = pd.read_csv(input_path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error(
            "Unable to load Part 2 feature data from %s.",
            safe_path(input_path),
            exc_info=True,
        )
        raise

    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}")

    weather_columns = sorted(
        column
        for column in frame.columns
        if column.startswith("weather_") and column != "weather_condition_count"
    )
    if not weather_columns:
        raise ValueError("No binary weather-category columns were found.")

    frame["date_time"] = pd.to_datetime(
        frame["date_time"], format=DATETIME_FORMAT, errors="coerce"
    )
    invalid_datetimes = int(frame["date_time"].isna().sum())
    if invalid_datetimes:
        raise ValueError(f"Input dataset contains {invalid_datetimes} invalid timestamps.")

    if frame["date_time"].duplicated().any():
        duplicate_count = int(frame["date_time"].duplicated().sum())
        raise ValueError(f"Input dataset contains {duplicate_count} duplicate timestamps.")

    frame = frame.sort_values("date_time", kind="stable").reset_index(drop=True)
    LOGGER.info(
        "Loaded Part 2 feature data from %s with %d rows and %d columns.",
        safe_path(input_path),
        frame.shape[0],
        frame.shape[1],
    )
    LOGGER.info("Detected %d binary weather-category columns.", len(weather_columns))
    return frame


def verify_congestion_category(frame: pd.DataFrame) -> tuple[float, float, float]:
    """Verify the existing congestion labels against traffic-volume quartiles."""
    q1, q2, q3 = frame["traffic_volume"].quantile([0.25, 0.50, 0.75]).to_numpy()
    expected = np.select(
        [
            frame["traffic_volume"] <= q1,
            frame["traffic_volume"] <= q2,
            frame["traffic_volume"] <= q3,
        ],
        CONGESTION_LABELS[:3],
        default=CONGESTION_LABELS[3],
    )
    actual = frame["congestion_category"].astype("string").str.strip()
    mismatch = actual.ne(pd.Series(expected, index=frame.index, dtype="string"))
    mismatch_count = int(mismatch.sum())
    if mismatch_count:
        raise ValueError(
            f"Found {mismatch_count} congestion labels inconsistent with quartile logic."
        )

    LOGGER.info("Verified quartile-based congestion labels for all %d rows.", len(frame))
    LOGGER.debug(
        "Traffic-volume quartiles: q1=%.4f, q2=%.4f, q3=%.4f.", q1, q2, q3
    )
    return float(q1), float(q2), float(q3)


def create_proxy_label(frame: pd.DataFrame) -> pd.DataFrame:
    """Create the required synthetic high-risk proxy classification target."""
    prepared = frame.copy()
    high_congestion = prepared["congestion_category"].isin(HIGH_CONGESTION_LABELS)
    risky_weather = prepared["is_severe_weather"].eq(1) | prepared[
        "is_low_visibility"
    ].eq(1)
    prepared["high_risk"] = (high_congestion & risky_weather).astype("int8")

    positive_count = int(prepared["high_risk"].sum())
    positive_rate = float(prepared["high_risk"].mean())
    LOGGER.info(
        "Created synthetic high_risk proxy with %d positive rows (%.4f%%).",
        positive_count,
        positive_rate * 100,
    )
    LOGGER.warning(
        "high_risk is a constructed proxy label and must not be interpreted as an "
        "observed or predicted accident outcome."
    )
    if positive_count == 0:
        raise ValueError("The proxy label contains no positive observations.")
    if positive_rate < 0.05:
        LOGGER.warning(
            "The proxy target is highly imbalanced: positive rate is %.4f%%.",
            positive_rate * 100,
        )
    return prepared


def common_predictors(frame: pd.DataFrame) -> list[str]:
    """Return a shared, leakage-conscious feature set for both supervised tasks."""
    weather_columns = sorted(
        column
        for column in frame.columns
        if column.startswith("weather_") and column != "weather_condition_count"
    )
    predictors = BASE_PREDICTORS + weather_columns
    predictors = list(dict.fromkeys(predictors))

    missing = [column for column in predictors if column not in frame.columns]
    if missing:
        raise ValueError(f"Predictor columns are missing: {missing}")
    forbidden = sorted(set(predictors).intersection(LEAKAGE_EXCLUSIONS))
    if forbidden:
        raise ValueError(f"Leakage-prone columns entered the predictor set: {forbidden}")
    if frame[predictors].isna().any().any():
        null_counts = frame[predictors].isna().sum()
        null_counts = null_counts[null_counts.gt(0)].to_dict()
        raise ValueError(f"Predictors contain missing values: {null_counts}")

    LOGGER.info("Defined a common supervised feature set with %d predictors.", len(predictors))
    LOGGER.debug("Common predictor columns: %s", predictors)
    return predictors


def chronological_split(
    frame: pd.DataFrame, test_fraction: float
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Split sorted observations into earlier training and later testing periods."""
    if not 0 < test_fraction < 1:
        raise ValueError("--test-fraction must be greater than 0 and less than 1.")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are required for a chronological split.")

    split_index = int(np.floor(len(frame) * (1 - test_fraction)))
    if split_index <= 0 or split_index >= len(frame):
        raise ValueError("The requested test fraction creates an empty partition.")

    train = frame.iloc[:split_index].copy()
    test = frame.iloc[split_index:].copy()
    if train["date_time"].max() >= test["date_time"].min():
        raise ValueError("Chronological split validation failed.")

    LOGGER.info(
        "Created chronological split: %d training rows and %d testing rows.",
        len(train),
        len(test),
    )
    LOGGER.info(
        "Training period ends %s; testing period begins %s.",
        train["date_time"].max().strftime(DATETIME_FORMAT),
        test["date_time"].min().strftime(DATETIME_FORMAT),
    )
    return train, test, split_index


def prepare_for_csv(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a CSV-ready copy with a stable timestamp representation."""
    output = frame.copy()
    output["date_time"] = output["date_time"].dt.strftime(DATETIME_FORMAT)
    return output


def write_csv(frame: pd.DataFrame, output_path: Path, description: str) -> None:
    """Write one modelling dataset and log the resulting shape."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepare_for_csv(frame).to_csv(output_path, index=False)
    LOGGER.info(
        "Saved %s to %s with %d rows and %d columns.",
        description,
        safe_path(output_path),
        frame.shape[0],
        frame.shape[1],
    )


def build_manifest(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    predictors: list[str],
    quartiles: tuple[float, float, float],
    input_path: Path,
    test_fraction: float,
    split_index: int,
) -> dict[str, object]:
    """Build the feature, target, proxy, split, and provenance manifest."""
    q1, q2, q3 = quartiles
    return {
        "manifest_version": 1,
        "source_dataset": safe_path(input_path),
        "source_sha256": sha256_file(input_path),
        "row_count": int(len(frame)),
        "column_count": int(frame.shape[1]),
        "date_range": {
            "start": frame["date_time"].min().strftime(DATETIME_FORMAT),
            "end": frame["date_time"].max().strftime(DATETIME_FORMAT),
        },
        "targets": {
            "regression": "traffic_volume",
            "classification": "high_risk",
        },
        "common_predictors": predictors,
        "leakage_exclusions": LEAKAGE_EXCLUSIONS,
        "scaling_policy": (
            "Part 2 dataset-level scaled columns are excluded. Any estimator scaling "
            "must be fitted on training data only inside a modelling pipeline."
        ),
        "proxy_label": {
            "name": "high_risk",
            "description": PROXY_LABEL_DESCRIPTION,
            "positive_count": int(frame["high_risk"].sum()),
            "negative_count": int(frame["high_risk"].eq(0).sum()),
            "positive_rate": float(frame["high_risk"].mean()),
            "limitation": (
                "This proxy is not an observed accident outcome and is suitable only "
                "for demonstrating the classification workflow."
            ),
        },
        "congestion_quartiles": {"q1": q1, "q2": q2, "q3": q3},
        "split": {
            "method": "chronological_holdout",
            "test_fraction_requested": test_fraction,
            "split_index": split_index,
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_start": train["date_time"].min().strftime(DATETIME_FORMAT),
            "train_end": train["date_time"].max().strftime(DATETIME_FORMAT),
            "test_start": test["date_time"].min().strftime(DATETIME_FORMAT),
            "test_end": test["date_time"].max().strftime(DATETIME_FORMAT),
        },
        "future_validation": {
            "recommended_cross_validator": "sklearn.model_selection.TimeSeriesSplit",
            "shuffle": False,
        },
    }


def write_manifest(manifest: dict[str, object], output_path: Path) -> None:
    """Write a human-readable JSON feature manifest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info("Saved feature manifest to %s.", safe_path(output_path))


def run_preparation(args: argparse.Namespace) -> None:
    """Execute the complete Part 3 data-preparation workflow."""
    frame = load_feature_data(args.input)
    quartiles = verify_congestion_category(frame)
    frame = create_proxy_label(frame)
    predictors = common_predictors(frame)
    train, test, split_index = chronological_split(frame, args.test_fraction)

    write_csv(frame, args.model_output, "complete modelling dataset")
    write_csv(train, args.train_output, "chronological training dataset")
    write_csv(test, args.test_output, "chronological testing dataset")

    manifest = build_manifest(
        frame,
        train,
        test,
        predictors,
        quartiles,
        args.input,
        args.test_fraction,
        split_index,
    )
    write_manifest(manifest, args.manifest_output)

    expected_outputs = [
        args.model_output,
        args.train_output,
        args.test_output,
        args.manifest_output,
    ]
    missing_outputs = [safe_path(path) for path in expected_outputs if not path.is_file()]
    if missing_outputs:
        raise OSError(f"Expected outputs were not created: {missing_outputs}")
    LOGGER.info("Part 3 modelling-data validation passed.")


def main() -> int:
    """Configure logging, prepare model data, and return a process exit code."""
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting Part 3 modelling-data preparation.")
    try:
        run_preparation(args)
    except (OSError, ValueError, pd.errors.ParserError):
        LOGGER.error(
            "Part 3 modelling-data preparation failed before all outputs were produced.",
            exc_info=True,
        )
        return 1
    LOGGER.info("Part 3 modelling-data preparation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
