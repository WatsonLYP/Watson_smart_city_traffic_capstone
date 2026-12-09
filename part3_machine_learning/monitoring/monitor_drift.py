"""Simulate feature-distribution drift monitoring for the traffic model.

The dataset is split chronologically into a reference window and a later current
window. Population Stability Index (PSI) is calculated with quantile bins learned
from the reference window and reused for the current window.
"""
from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
STABLE_THRESHOLD: Final[float] = 0.10
SIGNIFICANT_THRESHOLD: Final[float] = 0.25
EPSILON: Final[float] = 1e-6
DEFAULT_FEATURES: Final[list[str]] = [
    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour_sin",
    "hour_cos",
]


@dataclass(frozen=True)
class WindowMetadata:
    reference_rows: int
    current_rows: int
    reference_start: str
    reference_end: str
    current_start: str
    current_end: str


def part3_root() -> Path:
    script = Path(__file__).resolve()
    root = script.parents[1]
    if root.name != "part3_machine_learning":
        raise RuntimeError(
            "monitor_drift.py must be located in part3_machine_learning/monitoring/. "
            f"Resolved location: {script}"
        )
    return root


def repository_root() -> Path:
    return part3_root().parent


def default_paths() -> tuple[Path, Path, Path, Path, Path]:
    root = part3_root()
    return (
        root / "data" / "model_data.csv",
        root / "metrics" / "monitoring_report.csv",
        root / "reports" / "monitoring_summary.md",
        root / "figures" / "feature_drift_psi.png",
        root / "logs" / "monitoring.log",
    )


def parse_arguments() -> argparse.Namespace:
    input_path, output_path, summary_path, figure_path, log_path = default_paths()
    parser = argparse.ArgumentParser(
        description="Simulate feature-distribution drift monitoring with PSI."
    )
    parser.add_argument("--input", type=Path, default=input_path)
    parser.add_argument("--output", type=Path, default=output_path)
    parser.add_argument("--summary", type=Path, default=summary_path)
    parser.add_argument("--figure", type=Path, default=figure_path)
    parser.add_argument("--log-file", type=Path, default=log_path)
    parser.add_argument(
        "--features", nargs="+", default=DEFAULT_FEATURES,
        help="Numeric features to monitor.",
    )
    parser.add_argument(
        "--reference-fraction", type=float, default=0.70,
        help="Chronological fraction assigned to the reference window.",
    )
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--minimum-window-rows", type=int, default=100)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def configure_logging(path: Path, debug: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    LOGGER.setLevel(level)
    LOGGER.handlers.clear()
    LOGGER.propagate = False
    for handler in (
        logging.StreamHandler(),
        logging.FileHandler(path, mode="w", encoding="utf-8"),
    ):
        handler.setLevel(level)
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def safe_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


def validate_arguments(args: argparse.Namespace) -> None:
    if not 0.10 <= args.reference_fraction <= 0.90:
        raise ValueError("--reference-fraction must be between 0.10 and 0.90.")
    if not 2 <= args.bins <= 50:
        raise ValueError("--bins must be between 2 and 50.")
    if args.minimum_window_rows < 20:
        raise ValueError("--minimum-window-rows must be at least 20.")
    if not args.features:
        raise ValueError("At least one feature must be supplied.")
    if len(args.features) != len(set(args.features)):
        raise ValueError("Feature names must be unique.")


def load_data(path: Path, features: list[str]) -> pd.DataFrame:
    try:
        frame = pd.read_csv(path)
    except (FileNotFoundError, PermissionError, UnicodeDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load monitoring data from %s.", safe_path(path), exc_info=True)
        raise

    required = {"date_time", *features}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"Monitoring input is missing required columns: {missing}")

    frame["date_time"] = pd.to_datetime(frame["date_time"], errors="coerce")
    if frame["date_time"].isna().any():
        count = int(frame["date_time"].isna().sum())
        raise ValueError(f"Monitoring input contains {count} invalid timestamps.")

    for feature in features:
        frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
        missing_count = int(frame[feature].isna().sum())
        if missing_count:
            raise ValueError(
                f"Feature '{feature}' contains {missing_count} missing or non-numeric values."
            )
        if not np.isfinite(frame[feature]).all():
            raise ValueError(f"Feature '{feature}' contains non-finite values.")

    frame = frame.sort_values("date_time", kind="stable").reset_index(drop=True)
    LOGGER.info(
        "Loaded monitoring data from %s with %d rows and %d monitored features.",
        safe_path(path), len(frame), len(features),
    )
    return frame


def split_windows(
    frame: pd.DataFrame,
    reference_fraction: float,
    minimum_rows: int,
) -> tuple[pd.DataFrame, pd.DataFrame, WindowMetadata]:
    split_index = int(len(frame) * reference_fraction)
    reference = frame.iloc[:split_index].copy()
    current = frame.iloc[split_index:].copy()
    if len(reference) < minimum_rows or len(current) < minimum_rows:
        raise ValueError(
            "Reference and current windows must each contain at least "
            f"{minimum_rows} rows. Observed: reference={len(reference)}, current={len(current)}."
        )
    if reference["date_time"].max() > current["date_time"].min():
        raise ValueError("Chronological drift windows overlap unexpectedly.")
    metadata = WindowMetadata(
        reference_rows=len(reference),
        current_rows=len(current),
        reference_start=reference["date_time"].min().isoformat(),
        reference_end=reference["date_time"].max().isoformat(),
        current_start=current["date_time"].min().isoformat(),
        current_end=current["date_time"].max().isoformat(),
    )
    LOGGER.info(
        "Created chronological windows: reference=%d rows (%s to %s), current=%d rows (%s to %s).",
        metadata.reference_rows, metadata.reference_start, metadata.reference_end,
        metadata.current_rows, metadata.current_start, metadata.current_end,
    )
    return reference, current, metadata


def reference_bin_edges(reference: np.ndarray, bins: int) -> np.ndarray:
    probabilities = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, probabilities))
    if len(edges) < 3:
        minimum = float(np.min(reference))
        maximum = float(np.max(reference))
        if minimum == maximum:
            delta = max(abs(minimum) * 0.01, 0.5)
            edges = np.array([minimum - delta, minimum, minimum + delta], dtype=float)
        else:
            edges = np.linspace(minimum, maximum, min(bins, 10) + 1)
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    bins: int,
) -> tuple[float, int, float]:
    ref_values = reference.to_numpy(dtype=float)
    current_values = current.to_numpy(dtype=float)
    edges = reference_bin_edges(ref_values, bins)
    ref_counts, _ = np.histogram(ref_values, bins=edges)
    current_counts, _ = np.histogram(current_values, bins=edges)

    ref_share = ref_counts / ref_counts.sum()
    current_share = current_counts / current_counts.sum()
    ref_safe = np.clip(ref_share, EPSILON, None)
    current_safe = np.clip(current_share, EPSILON, None)
    psi_parts = (current_safe - ref_safe) * np.log(current_safe / ref_safe)
    psi = float(np.sum(psi_parts))
    max_bin_shift = float(np.max(np.abs(current_share - ref_share)))
    return psi, len(edges) - 1, max_bin_shift


def drift_level(psi: float) -> str:
    if psi < STABLE_THRESHOLD:
        return "STABLE"
    if psi < SIGNIFICANT_THRESHOLD:
        return "MODERATE"
    return "SIGNIFICANT"


def monitor_features(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    bins: int,
    metadata: WindowMetadata,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for feature in features:
        psi, effective_bins, max_bin_shift = population_stability_index(
            reference[feature], current[feature], bins
        )
        level = drift_level(psi)
        rows.append({
            "feature": feature,
            "psi": psi,
            "drift_level": level,
            "effective_bins": effective_bins,
            "reference_rows": metadata.reference_rows,
            "current_rows": metadata.current_rows,
            "reference_mean": reference[feature].mean(),
            "current_mean": current[feature].mean(),
            "mean_change": current[feature].mean() - reference[feature].mean(),
            "reference_std": reference[feature].std(ddof=1),
            "current_std": current[feature].std(ddof=1),
            "max_bin_share_shift": max_bin_shift,
            "reference_start": metadata.reference_start,
            "reference_end": metadata.reference_end,
            "current_start": metadata.current_start,
            "current_end": metadata.current_end,
        })
        log = LOGGER.warning if level == "SIGNIFICANT" else LOGGER.info
        log("Feature %s: PSI=%.6f, level=%s, bins=%d.", feature, psi, level, effective_bins)
    report = pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
    report["feature_status"] = np.where(
        report["drift_level"].eq("SIGNIFICANT"),
        "ALERT / Requires investigation",
        "PASS / Normal",
    )
    overall = (
        "ALERT / Requires investigation"
        if report["drift_level"].eq("SIGNIFICANT").any()
        else "PASS / Normal"
    )
    report.insert(0, "overall_status", overall)
    return report


def save_report(report: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path, index=False)
    LOGGER.info("Saved monitoring report to %s.", safe_path(path))


def save_figure(report: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = report.sort_values("psi", ascending=True)
    colours = ordered["drift_level"].map({
        "STABLE": "#2e7d32",
        "MODERATE": "#ed6c02",
        "SIGNIFICANT": "#d32f2f",
    })
    fig, axis = plt.subplots(figsize=(10, 5.5))
    axis.barh(ordered["feature"], ordered["psi"], color=colours)
    axis.axvline(STABLE_THRESHOLD, color="#ed6c02", linestyle="--", label="Moderate threshold (0.10)")
    axis.axvline(SIGNIFICANT_THRESHOLD, color="#d32f2f", linestyle="--", label="Alert threshold (0.25)")
    axis.set_xlabel("Population Stability Index (PSI)")
    axis.set_ylabel("Feature")
    axis.set_title("Feature Distribution Drift: Reference vs Current Window")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Saved PSI drift figure to %s.", safe_path(path))


def save_summary(report: pd.DataFrame, path: Path, bins: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overall = str(report["overall_status"].iloc[0])
    counts = report["drift_level"].value_counts().to_dict()
    lines = [
        "# Model Monitoring Summary",
        "",
        f"## Overall status: {overall}",
        "",
        "The monitoring simulation compares a chronological reference window with a later current window using Population Stability Index (PSI).",
        "",
        "## Policy",
        "",
        "- PSI < 0.10: STABLE",
        "- 0.10 <= PSI < 0.25: MODERATE",
        "- PSI >= 0.25: SIGNIFICANT",
        "- Overall ALERT is triggered when at least one monitored feature is SIGNIFICANT.",
        "",
        "## Window details",
        "",
        f"- Reference rows: {int(report['reference_rows'].iloc[0]):,}",
        f"- Reference period: {report['reference_start'].iloc[0]} to {report['reference_end'].iloc[0]}",
        f"- Current rows: {int(report['current_rows'].iloc[0]):,}",
        f"- Current period: {report['current_start'].iloc[0]} to {report['current_end'].iloc[0]}",
        f"- Requested reference quantile bins: {bins}",
        "",
        "## Drift counts",
        "",
        f"- STABLE: {counts.get('STABLE', 0)}",
        f"- MODERATE: {counts.get('MODERATE', 0)}",
        f"- SIGNIFICANT: {counts.get('SIGNIFICANT', 0)}",
        "",
        "## Feature results",
        "",
        "| Feature | PSI | Level | Status | Reference mean | Current mean |",
        "|---|---:|---|---|---:|---:|",
    ]
    for row in report.itertuples(index=False):
        lines.append(
            f"| {row.feature} | {row.psi:.6f} | {row.drift_level} | "
            f"{row.feature_status} | {row.reference_mean:.4f} | {row.current_mean:.4f} |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "PSI is an early-warning indicator of distribution change. It does not prove that model accuracy has deteriorated, identify the cause of a shift, or determine whether the shift is harmful. Significant drift requires investigation, data-quality review, segment analysis, and performance evaluation when observed outcomes become available.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Saved monitoring summary to %s.", safe_path(path))


def print_user_output(report: pd.DataFrame) -> None:
    overall = report["overall_status"].iloc[0]
    print(f"\nOverall monitoring status: {overall}\n")
    print(report[["feature", "psi", "drift_level", "feature_status"]].to_string(index=False))
    print("\nPSI indicates distribution shift, not confirmed model-performance degradation.")


def run(args: argparse.Namespace) -> None:
    validate_arguments(args)
    frame = load_data(args.input, args.features)
    reference, current, metadata = split_windows(
        frame, args.reference_fraction, args.minimum_window_rows
    )
    report = monitor_features(reference, current, args.features, args.bins, metadata)
    save_report(report, args.output)
    save_summary(report, args.summary, args.bins)
    save_figure(report, args.figure)
    print_user_output(report)
    LOGGER.info("Overall monitoring status: %s.", report["overall_status"].iloc[0])


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting feature-distribution drift monitoring simulation.")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, TypeError, pd.errors.ParserError):
        LOGGER.error("Monitoring simulation failed.", exc_info=True)
        return 1
    LOGGER.info("Monitoring simulation completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
