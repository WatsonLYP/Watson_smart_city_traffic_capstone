"""Mini command-line application for querying engineered traffic data."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Final

import pandas as pd

LOGGER = logging.getLogger(__name__)
DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
REQUIRED_COLUMNS: Final[set[str]] = {
    "date_time", "hour", "day_of_week", "is_weekend", "holiday",
    "temp_celsius", "traffic_volume", "congestion_category",
}


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_paths() -> tuple[Path, Path]:
    root = repository_root()
    return (
        root / "data" / "processed" / "metro_traffic_features.csv",
        root / "part2_python" / "logs" / "traffic_cli.log",
    )


def safe_path(path: Path) -> str:
    """Return a repository-relative path so logs do not expose user folders."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


def configure_logging(log_file: Path, debug: bool = False) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    LOGGER.setLevel(level)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(console)
    LOGGER.addHandler(file_handler)


def build_parser() -> argparse.ArgumentParser:
    input_path, log_path = default_paths()
    parser = argparse.ArgumentParser(
        description="Query and summarize the Smart City traffic feature dataset."
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument("--debug", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)

    lookup = commands.add_parser("lookup", help="Retrieve an exact timestamp.")
    lookup.add_argument("timestamp")

    high = commands.add_parser("high-traffic", help="List high-traffic periods.")
    high.add_argument("--limit", type=int, default=10)
    high.add_argument("--minimum", type=int, default=5500)

    commands.add_parser("compare-day-type", help="Compare weekdays and weekends.")

    recommend = commands.add_parser("recommend", help="Recommend low-traffic hours.")
    recommend.add_argument(
        "--day-type", choices=["weekday", "weekend", "all"], default="weekday"
    )
    recommend.add_argument("--top", type=int, default=3)

    weather = commands.add_parser("weather-summary", help="Summarize a weather condition.")
    weather.add_argument("--condition", required=True)
    return parser


def load_data(input_path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(input_path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load feature dataset: %s", safe_path(input_path), exc_info=True)
        raise
    missing = sorted(REQUIRED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"Feature dataset is missing columns: {missing}")
    frame["date_time"] = pd.to_datetime(
        frame["date_time"], format=DATETIME_FORMAT, errors="coerce"
    )
    if frame["date_time"].isna().any():
        raise ValueError("Feature dataset contains invalid timestamps.")
    LOGGER.info(
        "Loaded CLI dataset from %s with %d rows and %d columns.",
        safe_path(input_path), frame.shape[0], frame.shape[1]
    )
    return frame


def weather_columns_present(row: pd.Series) -> str:
    conditions = []
    for column, value in row.items():
        if column.startswith("weather_") and column != "weather_condition_count" and value == 1:
            conditions.append(column.removeprefix("weather_").replace("_", " ").title())
    return ", ".join(conditions) if conditions else "Not recorded"


def lookup_timestamp(frame: pd.DataFrame, value: str) -> str:
    try:
        timestamp = pd.to_datetime(value, format=DATETIME_FORMAT, errors="raise")
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Invalid timestamp {value!r}; expected {DATETIME_FORMAT}."
        ) from exc
    match = frame.loc[frame["date_time"].eq(timestamp)]
    if match.empty:
        return f"No observation was found for {timestamp.strftime(DATETIME_FORMAT)}."
    row = match.iloc[0]
    return "\n".join([
        f"Timestamp: {timestamp.strftime(DATETIME_FORMAT)}",
        f"Traffic volume: {int(row['traffic_volume']):,}",
        f"Congestion category: {row['congestion_category']}",
        f"Temperature: {float(row['temp_celsius']):.2f} °C",
        f"Holiday: {row['holiday']}",
        f"Weather conditions: {weather_columns_present(row)}",
    ])


def high_traffic(frame: pd.DataFrame, limit: int, minimum: int) -> str:
    if limit <= 0:
        raise ValueError("--limit must be greater than zero.")
    if minimum < 0:
        raise ValueError("--minimum cannot be negative.")
    selected = frame.loc[frame["traffic_volume"].ge(minimum)].nlargest(limit, "traffic_volume")
    if selected.empty:
        return f"No observations have traffic volume at or above {minimum:,}."
    lines = [f"Top {len(selected)} observations at or above {minimum:,} vehicles:"]
    for row in selected.itertuples(index=False):
        lines.append(
            f"- {row.date_time.strftime(DATETIME_FORMAT)} | "
            f"{int(row.traffic_volume):,} vehicles | {row.congestion_category}"
        )
    return "\n".join(lines)


def compare_day_type(frame: pd.DataFrame) -> str:
    working = frame.assign(day_type=frame["is_weekend"].map({0: "Weekday", 1: "Weekend"}))
    overall = working.groupby("day_type", observed=True)["traffic_volume"].mean()
    hourly = working.groupby(["day_type", "hour"], observed=True)["traffic_volume"].mean().reset_index()
    lines = ["Weekday versus weekend traffic:"]
    for day_type in ["Weekday", "Weekend"]:
        subset = hourly.loc[hourly["day_type"].eq(day_type)]
        peak = subset.loc[subset["traffic_volume"].idxmax()]
        lines.append(
            f"- {day_type}: average {overall[day_type]:,.2f}; "
            f"peak hour {int(peak['hour']):02d}:00 at {peak['traffic_volume']:,.2f}."
        )
    lines.append(
        f"- Weekday minus weekend average: "
        f"{float(overall['Weekday'] - overall['Weekend']):,.2f} vehicles."
    )
    return "\n".join(lines)


def recommend_hours(frame: pd.DataFrame, day_type: str, top: int) -> str:
    if top <= 0 or top > 24:
        raise ValueError("--top must be between 1 and 24.")
    selected = frame
    if day_type == "weekday":
        selected = frame.loc[frame["is_weekend"].eq(0)]
    elif day_type == "weekend":
        selected = frame.loc[frame["is_weekend"].eq(1)]
    summary = selected.groupby("hour", observed=True)["traffic_volume"].agg(
        average="mean", observations="size"
    ).nsmallest(top, "average")
    lines = [f"Recommended lower-traffic hours for {day_type} travel:"]
    for hour, row in summary.iterrows():
        lines.append(
            f"- {int(hour):02d}:00-{(int(hour)+1)%24:02d}:00 | "
            f"historical average {row['average']:,.2f} vehicles "
            f"({int(row['observations']):,} observations)"
        )
    lines.append("Recommendation is based on historical averages, not live conditions.")
    return "\n".join(lines)


def weather_summary(frame: pd.DataFrame, condition: str) -> str:
    column = f"weather_{condition.strip().lower().replace(' ', '_')}"
    known = sorted(
        c.removeprefix("weather_").replace("_", " ").title()
        for c in frame.columns
        if c.startswith("weather_") and c != "weather_condition_count"
    )
    if column not in frame.columns:
        raise ValueError(f"Unknown weather condition {condition!r}. Available: {', '.join(known)}")
    present = frame.loc[frame[column].eq(1)]
    if present.empty:
        return f"No timestamp observations contain {condition.title()}."
    overall = float(frame["traffic_volume"].mean())
    average = float(present["traffic_volume"].mean())
    return "\n".join([
        f"Weather condition: {condition.title()}",
        f"Timestamp observations: {len(present):,}",
        f"Average traffic when present: {average:,.2f}",
        f"Overall average traffic: {overall:,.2f}",
        f"Difference from overall average: {average-overall:+,.2f}",
    ])


def command_arguments(args: argparse.Namespace) -> dict[str, object]:
    """Return only command-specific values, excluding local paths and settings."""
    excluded = {"input", "log_file", "debug", "command"}
    return {key: value for key, value in vars(args).items() if key not in excluded}


def dispatch(frame: pd.DataFrame, args: argparse.Namespace) -> str:
    LOGGER.info(
        "Command invoked: %s | arguments: %s",
        args.command,
        command_arguments(args),
    )
    if args.command == "lookup":
        return lookup_timestamp(frame, args.timestamp)
    if args.command == "high-traffic":
        return high_traffic(frame, args.limit, args.minimum)
    if args.command == "compare-day-type":
        return compare_day_type(frame)
    if args.command == "recommend":
        return recommend_hours(frame, args.day_type, args.top)
    if args.command == "weather-summary":
        return weather_summary(frame, args.condition)
    raise ValueError(f"Unsupported command: {args.command}")


def main() -> int:
    args = build_parser().parse_args()
    configure_logging(args.log_file, args.debug)
    try:
        result = dispatch(load_data(args.input), args)
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        LOGGER.error("Command failed: %s", exc, exc_info=args.debug)
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
