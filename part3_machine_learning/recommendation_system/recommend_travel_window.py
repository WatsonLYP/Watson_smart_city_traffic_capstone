"""Recommend historically lower-traffic travel windows for the I-94 corridor.

The capstone dataset represents one westbound corridor, so this tool recommends
travel timing rather than alternate routes. Recommendations are based on saved
historical observations and are not real-time traffic forecasts.

Run from the repository root, for example:

    python part3_machine_learning/recommendation_system/recommend_travel_window.py \
        --day-type weekday --weather clear --top-n 3
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
DATETIME_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"
VALID_DAY_TYPES: Final[set[str]] = {"weekday", "weekend", "all"}
VALID_HOLIDAY_FILTERS: Final[set[str]] = {"exclude", "include", "only", "all"}


@dataclass(frozen=True)
class RecommendationContext:
    day_type: str
    month: int | None
    weather: str | None
    holiday: str
    min_observations: int
    top_n: int


def part3_root() -> Path:
    """Return part3_machine_learning from this script's expected location."""
    script_path = Path(__file__).resolve()
    root = script_path.parents[1]
    if root.name != "part3_machine_learning":
        raise RuntimeError(
            "recommend_travel_window.py must be located at "
            "part3_machine_learning/recommendation_system/. "
            f"Resolved location: {script_path}"
        )
    return root


def repository_root() -> Path:
    return part3_root().parent


def default_paths() -> tuple[Path, Path, Path, Path]:
    root = part3_root()
    return (
        root / "data" / "model_data.csv",
        root / "metrics" / "recommendation_windows.csv",
        root / "reports" / "recommendation_examples.md",
        root / "logs" / "recommendation_system.log",
    )


def parse_arguments() -> argparse.Namespace:
    input_path, output_path, report_path, log_path = default_paths()
    parser = argparse.ArgumentParser(
        description=(
            "Recommend historically lower-traffic one-hour travel windows for the "
            "single I-94 corridor represented by the capstone dataset."
        )
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--output", type=Path, default=output_path)
    parser.add_argument("--report", type=Path, default=report_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument(
        "--day-type", choices=sorted(VALID_DAY_TYPES), default="weekday"
    )
    parser.add_argument(
        "--month", type=int, default=None,
        help="Optional calendar month from 1 to 12.",
    )
    parser.add_argument(
        "--weather", type=str, default=None,
        help=(
            "Optional weather category, for example clear, clouds, rain, mist, fog, "
            "snow, drizzle, haze, smoke, squall, or thunderstorm."
        ),
    )
    parser.add_argument(
        "--holiday", choices=sorted(VALID_HOLIDAY_FILTERS), default="exclude",
        help=(
            "Holiday filter: exclude (default), include, only, or all. "
            "'include' currently has the same effect as 'all' and is retained for "
            "plain-language CLI readability."
        ),
    )
    parser.add_argument("--top-n", type=int, default=3)
    parser.add_argument("--min-observations", type=int, default=30)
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
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
    ):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def safe_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


def validate_arguments(args: argparse.Namespace) -> RecommendationContext:
    if args.month is not None and not 1 <= args.month <= 12:
        raise ValueError("--month must be between 1 and 12.")
    if args.top_n < 1 or args.top_n > 24:
        raise ValueError("--top-n must be between 1 and 24.")
    if args.min_observations < 1:
        raise ValueError("--min-observations must be at least 1.")
    weather = args.weather.strip().lower().replace(" ", "_") if args.weather else None
    return RecommendationContext(
        day_type=args.day_type,
        month=args.month,
        weather=weather,
        holiday=args.holiday,
        min_observations=args.min_observations,
        top_n=args.top_n,
    )


def load_data(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load recommendation data from %s.", safe_path(path), exc_info=True)
        raise

    required = {"date_time", "traffic_volume"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {missing}")

    frame["date_time"] = pd.to_datetime(
        frame["date_time"], format=DATETIME_FORMAT, errors="coerce"
    )
    invalid_dates = int(frame["date_time"].isna().sum())
    if invalid_dates:
        raise ValueError(f"Input dataset contains {invalid_dates} invalid timestamps.")

    frame["traffic_volume"] = pd.to_numeric(frame["traffic_volume"], errors="coerce")
    invalid_traffic = int(frame["traffic_volume"].isna().sum())
    if invalid_traffic:
        raise ValueError(f"Input dataset contains {invalid_traffic} invalid traffic values.")
    if frame["traffic_volume"].lt(0).any():
        raise ValueError("Input dataset contains negative traffic-volume values.")

    if "hour" not in frame:
        frame["hour"] = frame["date_time"].dt.hour
    if "month" not in frame:
        frame["month"] = frame["date_time"].dt.month
    if "is_weekend" not in frame:
        frame["is_weekend"] = frame["date_time"].dt.dayofweek.ge(5).astype("int8")
    if "is_holiday" not in frame:
        if "holiday" not in frame:
            raise ValueError("Input requires either is_holiday or holiday.")
        frame["is_holiday"] = (
            frame["holiday"].astype("string").str.strip().str.lower().ne("non-holiday")
        ).astype("int8")

    LOGGER.info(
        "Loaded recommendation data from %s with %d rows and %d columns.",
        safe_path(path), frame.shape[0], frame.shape[1],
    )
    return frame


def available_weather_categories(frame: pd.DataFrame) -> list[str]:
    categories = []
    for column in frame.columns:
        if not column.startswith("weather_"):
            continue
        if column in {"weather_condition_count", "weather_main", "weather_description"}:
            continue
        values = pd.to_numeric(frame[column], errors="coerce").dropna().unique()
        if set(values).issubset({0, 1}):
            categories.append(column.removeprefix("weather_"))
    return sorted(categories)


def apply_context(frame: pd.DataFrame, context: RecommendationContext) -> pd.DataFrame:
    filtered = frame.copy()
    LOGGER.info("Starting recommendation filtering with %d rows.", len(filtered))

    if context.day_type == "weekday":
        filtered = filtered.loc[filtered["is_weekend"].eq(0)]
    elif context.day_type == "weekend":
        filtered = filtered.loc[filtered["is_weekend"].eq(1)]
    LOGGER.info("Rows after day-type filter (%s): %d.", context.day_type, len(filtered))

    if context.month is not None:
        filtered = filtered.loc[filtered["month"].eq(context.month)]
        LOGGER.info("Rows after month filter (%d): %d.", context.month, len(filtered))

    if context.holiday == "exclude":
        filtered = filtered.loc[filtered["is_holiday"].eq(0)]
    elif context.holiday == "only":
        filtered = filtered.loc[filtered["is_holiday"].eq(1)]
    LOGGER.info("Rows after holiday filter (%s): %d.", context.holiday, len(filtered))

    if context.weather:
        weather_column = f"weather_{context.weather}"
        available = available_weather_categories(frame)
        if weather_column not in frame.columns:
            raise ValueError(
                f"Unknown weather category '{context.weather}'. "
                f"Available categories: {', '.join(available)}"
            )
        filtered = filtered.loc[pd.to_numeric(filtered[weather_column], errors="coerce").eq(1)]
        LOGGER.info("Rows after weather filter (%s): %d.", context.weather, len(filtered))

    if filtered.empty:
        raise ValueError(
            "No historical observations match the requested context. "
            "Remove a filter or select a broader context."
        )
    return filtered


def Wilson_lower_bound(successes: pd.Series, totals: pd.Series, z: float = 1.96) -> pd.Series:
    """Return a Wilson lower bound for congestion proportion, used descriptively."""
    p = successes / totals
    denominator = 1 + z**2 / totals
    centre = p + z**2 / (2 * totals)
    adjustment = z * np.sqrt((p * (1 - p) + z**2 / (4 * totals)) / totals)
    return (centre - adjustment) / denominator


def build_hourly_profile(
    filtered: pd.DataFrame, context: RecommendationContext
) -> pd.DataFrame:
    work = filtered.copy()
    if "congestion_category" in work:
        work["high_or_severe_congestion"] = work["congestion_category"].isin(
            ["High", "Severe"]
        )
    else:
        work["high_or_severe_congestion"] = False

    profile = work.groupby("hour", as_index=False).agg(
        observations=("traffic_volume", "size"),
        average_traffic=("traffic_volume", "mean"),
        median_traffic=("traffic_volume", "median"),
        traffic_std=("traffic_volume", "std"),
        p25_traffic=("traffic_volume", lambda values: values.quantile(0.25)),
        p75_traffic=("traffic_volume", lambda values: values.quantile(0.75)),
        high_or_severe_count=("high_or_severe_congestion", "sum"),
    )
    profile["traffic_std"] = profile["traffic_std"].fillna(0.0)
    profile["high_or_severe_rate"] = (
        profile["high_or_severe_count"] / profile["observations"]
    )
    profile["congestion_rate_lower_95"] = Wilson_lower_bound(
        profile["high_or_severe_count"], profile["observations"]
    )

    eligible = profile.loc[
        profile["observations"].ge(context.min_observations)
    ].copy()
    excluded_hours = sorted(set(profile["hour"]) - set(eligible["hour"]))
    if excluded_hours:
        LOGGER.warning(
            "Excluded %d hourly windows with fewer than %d observations: %s.",
            len(excluded_hours), context.min_observations, excluded_hours,
        )
    if eligible.empty:
        counts = profile.set_index("hour")["observations"].to_dict()
        raise ValueError(
            "No hourly window meets the minimum-observation requirement. "
            f"Observed hourly counts: {counts}. Lower --min-observations or broaden filters."
        )

    eligible = eligible.sort_values(
        ["average_traffic", "high_or_severe_rate", "traffic_std", "hour"],
        ascending=[True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)
    eligible["rank"] = np.arange(1, len(eligible) + 1)
    eligible["start_hour"] = eligible["hour"].astype(int)
    eligible["end_hour"] = (eligible["start_hour"] + 1) % 24
    return eligible


def hour_label(hour: int) -> str:
    return f"{hour:02d}:00"


def context_label(context: RecommendationContext) -> str:
    parts = [context.day_type]
    if context.month is not None:
        parts.append(f"month {context.month}")
    if context.weather:
        parts.append(f"{context.weather.replace('_', ' ')} weather")
    holiday_text = {
        "exclude": "excluding holidays",
        "only": "holidays only",
        "all": "including all holiday states",
        "include": "including holidays",
    }[context.holiday]
    parts.append(holiday_text)
    return ", ".join(parts)


def add_recommendations(
    ranked_profile: pd.DataFrame, context: RecommendationContext
) -> pd.DataFrame:
    selected = ranked_profile.head(context.top_n).copy()
    selected["context"] = context_label(context)
    selected["window"] = selected.apply(
        lambda row: f"{hour_label(int(row['start_hour']))}-{hour_label(int(row['end_hour']))}",
        axis=1,
    )
    selected["recommendation"] = selected.apply(
        lambda row: (
            f"For {context_label(context)}, consider travelling between "
            f"{hour_label(int(row['start_hour']))} and {hour_label(int(row['end_hour']))}. "
            f"This window averaged {row['average_traffic']:,.0f} vehicles across "
            f"{int(row['observations']):,} historical observations."
        ),
        axis=1,
    )
    selected["boundary"] = (
        "Historical timing guidance for one corridor; not a real-time forecast or route recommendation."
    )
    columns = [
        "rank", "context", "window", "start_hour", "end_hour", "observations",
        "average_traffic", "median_traffic", "traffic_std", "p25_traffic",
        "p75_traffic", "high_or_severe_rate", "recommendation", "boundary",
    ]
    return selected[columns]


def write_outputs(
    recommendations: pd.DataFrame,
    filtered_rows: int,
    output_path: Path,
    report_path: Path,
    context: RecommendationContext,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output_path, index=False)
    LOGGER.info(
        "Saved %d recommendation windows to %s.",
        len(recommendations), safe_path(output_path),
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Historical Travel-Timing Recommendations",
        "",
        f"- Context: {context_label(context)}",
        f"- Matching historical rows: {filtered_rows:,}",
        f"- Minimum observations per candidate hour: {context.min_observations:,}",
        "",
        "## Recommended windows",
        "",
    ]
    for row in recommendations.itertuples(index=False):
        lines.extend([
            f"### {int(row.rank)}. {row.window}",
            "",
            row.recommendation,
            "",
            f"- Median traffic: {row.median_traffic:,.0f} vehicles",
            f"- Interquartile range: {row.p25_traffic:,.0f} to {row.p75_traffic:,.0f}",
            f"- High/Severe congestion rate: {row.high_or_severe_rate:.2%}",
            "",
        ])
    lines.extend([
        "## Interpretation boundary",
        "",
        "These results summarize historical hourly patterns for one westbound I-94 corridor. "
        "They are timing recommendations, not alternate-route guidance or real-time forecasts. "
        "Incidents, roadworks, special events, and current conditions can make actual traffic differ.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved recommendation report to %s.", safe_path(report_path))


def print_user_output(recommendations: pd.DataFrame) -> None:
    print("\nHistorical travel-timing recommendations\n")
    for row in recommendations.itertuples(index=False):
        print(f"{int(row.rank)}. {row.recommendation}")
    print(
        "\nBoundary: historical guidance for one corridor; not real-time traffic "
        "information or alternate-route navigation."
    )


def run(args: argparse.Namespace) -> None:
    context = validate_arguments(args)
    frame = load_data(args.input)
    filtered = apply_context(frame, context)
    profile = build_hourly_profile(filtered, context)
    recommendations = add_recommendations(profile, context)
    write_outputs(
        recommendations, len(filtered), args.output, args.report, context
    )
    print_user_output(recommendations)
    LOGGER.info(
        "Recommendation workflow completed for context: %s.", context_label(context)
    )


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting historical travel-timing recommendation workflow.")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, pd.errors.ParserError):
        LOGGER.error("Recommendation workflow failed.", exc_info=True)
        return 1
    LOGGER.info("Recommendation workflow completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
