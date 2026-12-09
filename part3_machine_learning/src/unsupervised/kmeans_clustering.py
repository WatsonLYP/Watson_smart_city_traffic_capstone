"""Evaluate K-means solutions and profile stable traffic-condition clusters."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
FEATURES = [
    "traffic_volume", "hour_sin", "hour_cos", "temp_celsius", "clouds_all",
    "rain_1h", "snow_1h", "is_weekend", "is_holiday",
    "is_low_visibility", "is_severe_weather", "has_precipitation",
]
PROFILE_COLUMNS = [
    "traffic_volume", "temp_celsius", "clouds_all", "rain_1h", "snow_1h",
    "is_weekend", "is_holiday", "is_low_visibility", "is_severe_weather",
    "has_precipitation",
]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    part3 = repository_root() / "part3_machine_learning"
    return (
        part3 / "data" / "model_data.csv",
        part3 / "models" / "kmeans_pipeline.joblib",
        part3 / "metrics",
        part3 / "figures",
        part3 / "reports" / "kmeans_interpretations.md",
        part3 / "logs" / "kmeans_clustering.log",
    )


def parse_arguments() -> argparse.Namespace:
    data, model, metrics, figures, report, log = default_paths()
    parser = argparse.ArgumentParser(
        description="Cluster Part 3 traffic conditions with stable K-means segments."
    )
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--model-output", type=Path, default=model)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--report-output", type=Path, default=report)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--min-k", type=int, default=2)
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--min-cluster-share", type=float, default=0.01)
    parser.add_argument("--silhouette-sample", type=int, default=10000)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def safe_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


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


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date_time"])
    required = set(FEATURES + PROFILE_COLUMNS + [
        "date_time", "hour", "congestion_category"
    ])
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Model data is missing columns: {missing}")
    if data[FEATURES].isna().any().any():
        raise ValueError("Clustering features contain missing values.")
    LOGGER.info(
        "Loaded %d observations with %d clustering features from %s.",
        len(data), len(FEATURES), safe_path(path),
    )
    LOGGER.debug("Clustering features: %s", FEATURES)
    return data


def evaluate_solutions(
    scaled_features: np.ndarray,
    min_k: int,
    max_k: int,
    sample_size: int,
    min_cluster_share: float,
) -> pd.DataFrame:
    if min_k < 2 or max_k < min_k:
        raise ValueError("Require 2 <= min-k <= max-k.")
    if not 0 < min_cluster_share < 1:
        raise ValueError("--min-cluster-share must be between 0 and 1.")

    rows = []
    observation_count = len(scaled_features)
    for k in range(min_k, max_k + 1):
        candidate = KMeans(
            n_clusters=k, n_init=20, random_state=RANDOM_STATE
        )
        labels = candidate.fit_predict(scaled_features)
        counts = pd.Series(labels).value_counts()
        silhouette_sample = (
            min(sample_size, observation_count) if sample_size > 0 else None
        )
        score = silhouette_score(
            scaled_features,
            labels,
            sample_size=silhouette_sample,
            random_state=RANDOM_STATE,
        )
        smallest = int(counts.min())
        smallest_share = smallest / observation_count
        eligible = smallest_share >= min_cluster_share
        rows.append({
            "k": k,
            "inertia": float(candidate.inertia_),
            "silhouette_score": float(score),
            "smallest_cluster": smallest,
            "smallest_cluster_share": smallest_share,
            "largest_cluster": int(counts.max()),
            "eligible": eligible,
        })
        LOGGER.info(
            "k=%d inertia=%.2f silhouette=%.4f smallest_cluster=%d "
            "smallest_share=%.4f eligible=%s.",
            k, candidate.inertia_, score, smallest, smallest_share, eligible,
        )
    return pd.DataFrame(rows)


def select_k(evaluation: pd.DataFrame) -> tuple[int, int]:
    unconstrained_k = int(
        evaluation.sort_values(
            ["silhouette_score", "k"], ascending=[False, True]
        ).iloc[0]["k"]
    )
    eligible = evaluation.loc[evaluation["eligible"]].copy()
    if eligible.empty:
        raise ValueError(
            "No evaluated solution satisfies the minimum cluster-share rule. "
            "Lower --min-cluster-share or broaden the evaluated k range."
        )
    selected_k = int(
        eligible.sort_values(
            ["silhouette_score", "k"], ascending=[False, True]
        ).iloc[0]["k"]
    )
    if selected_k != unconstrained_k:
        LOGGER.warning(
            "Rejected unconstrained silhouette winner k=%d because at least one "
            "cluster was below the minimum share; selected eligible k=%d.",
            unconstrained_k, selected_k,
        )
    return selected_k, unconstrained_k


def circular_mean_hour(group: pd.DataFrame) -> float:
    mean_sine = float(group["hour_sin"].mean())
    mean_cosine = float(group["hour_cos"].mean())
    angle = np.arctan2(mean_sine, mean_cosine)
    return float((angle % (2 * np.pi)) * 24 / (2 * np.pi))


def build_profiles(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster, group in data.groupby("cluster", sort=True):
        row = {
            "cluster": int(cluster),
            "observations": int(len(group)),
            "share": float(len(group) / len(data)),
            "typical_hour_circular": circular_mean_hour(group),
        }
        row.update({column: float(group[column].mean()) for column in PROFILE_COLUMNS})
        rows.append(row)
    return pd.DataFrame(rows)


def time_period(hour: float) -> str:
    if hour < 6:
        return "overnight/early-morning"
    if hour < 10:
        return "morning peak"
    if hour < 16:
        return "midday"
    if hour < 19:
        return "evening peak"
    return "evening"


def interpret_cluster(row: object, min_cluster_share: float) -> str:
    volume = (
        "lower" if row.traffic_volume < 2500
        else "higher" if row.traffic_volume > 4500
        else "moderate"
    )
    weather = []
    if row.is_low_visibility >= 0.25:
        weather.append("frequent low visibility")
    if row.is_severe_weather >= 0.25:
        weather.append("frequent severe weather")
    if row.has_precipitation >= 0.25:
        weather.append("frequent precipitation")
    weather_description = ", ".join(weather) if weather else "mostly non-severe weather"
    stability = (
        "This is a very small subgroup and should be treated as an extreme-condition "
        "segment rather than a stable general traffic segment."
        if row.share < min_cluster_share
        else "This cluster meets the minimum size rule used for final model selection."
    )
    return (
        f"Cluster {int(row.cluster)} contains {int(row.observations):,} observations "
        f"({row.share:.1%}) and represents {volume} traffic. Its circular typical "
        f"hour is approximately {row.typical_hour_circular:04.1f}:00 "
        f"({time_period(row.typical_hour_circular)}), with {weather_description}. "
        f"{stability}"
    )


def selection_plot(
    evaluation: pd.DataFrame,
    selected_k: int,
    min_share: float,
    output: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    axes[0].plot(evaluation["k"], evaluation["inertia"], "o-")
    axes[0].set(title="Inertia", xlabel="k", ylabel="Inertia")

    colours = np.where(evaluation["eligible"], "tab:orange", "tab:red")
    axes[1].plot(evaluation["k"], evaluation["silhouette_score"], color="0.7")
    axes[1].scatter(
        evaluation["k"], evaluation["silhouette_score"], c=colours, s=55
    )
    axes[1].axvline(selected_k, linestyle="--", color="gray", label=f"Selected k={selected_k}")
    axes[1].set(title="Silhouette score", xlabel="k", ylabel="Score")
    axes[1].legend()

    axes[2].plot(evaluation["k"], evaluation["smallest_cluster_share"], "o-")
    axes[2].axhline(
        min_share, linestyle="--", color="red", label=f"Minimum {min_share:.1%}"
    )
    axes[2].axvline(selected_k, linestyle="--", color="gray")
    axes[2].set(title="Smallest cluster share", xlabel="k", ylabel="Share")
    axes[2].legend()

    for axis in axes:
        axis.grid(alpha=0.2)
    fig.suptitle("K-means Model Selection with Minimum Cluster-Size Rule")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def profile_plot(profiles: pd.DataFrame, output: Path) -> None:
    columns = [
        "traffic_volume", "temp_celsius", "clouds_all", "is_low_visibility",
        "is_severe_weather", "has_precipitation",
    ]
    relative = profiles.set_index("cluster")[columns].copy()
    denominator = (relative.max() - relative.min()).replace(0, 1)
    relative = (relative - relative.min()) / denominator

    fig, axis = plt.subplots(figsize=(10, 5.5))
    image = axis.imshow(relative, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    axis.set_xticks(
        range(len(columns)),
        [column.replace("_", " ").title() for column in columns],
        rotation=30,
        ha="right",
    )
    axis.set_yticks(
        range(len(relative)), [f"Cluster {cluster}" for cluster in relative.index]
    )
    axis.set_title("Relative K-means Cluster Profiles")
    fig.colorbar(image, ax=axis, label="Within-feature relative level")
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def hourly_plot(data: pd.DataFrame, output: Path) -> None:
    hourly = data.groupby(["cluster", "hour"])["traffic_volume"].mean()
    all_hours = pd.Index(range(24), name="hour")

    fig, axis = plt.subplots(figsize=(10, 6))
    for cluster in sorted(data["cluster"].unique()):
        series = hourly.loc[cluster].reindex(all_hours)
        axis.plot(
            series.index,
            series.values,
            marker="o",
            markersize=3,
            label=f"Cluster {cluster}",
        )
    axis.set(
        title="Average Traffic Volume by Hour and Cluster",
        xlabel="Hour",
        ylabel="Average traffic volume",
        xticks=range(0, 24, 2),
    )
    axis.legend(ncol=2)
    axis.grid(alpha=0.2)
    fig.text(
        0.5,
        0.01,
        "Gaps indicate hours with no observations assigned to that cluster.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    data = load_data(args.data)
    for directory in (
        args.metrics_dir, args.figures_dir, args.model_output.parent,
        args.report_output.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    scaled = StandardScaler().fit_transform(data[FEATURES])
    evaluation = evaluate_solutions(
        scaled,
        args.min_k,
        args.max_k,
        args.silhouette_sample,
        args.min_cluster_share,
    )
    selected_k, unconstrained_k = select_k(evaluation)

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("kmeans", KMeans(
            n_clusters=selected_k, n_init=20, random_state=RANDOM_STATE
        )),
    ])
    data["cluster"] = pipeline.fit_predict(data[FEATURES])
    profiles = build_profiles(data)
    final_smallest_share = float(profiles["share"].min())
    if final_smallest_share < args.min_cluster_share:
        raise ValueError("Final clustering unexpectedly violates the minimum share rule.")

    evaluation.to_csv(args.metrics_dir / "kmeans_evaluation.csv", index=False)
    profiles.to_csv(args.metrics_dir / "kmeans_cluster_profiles.csv", index=False)
    data.to_csv(
        repository_root() / "part3_machine_learning" / "data" /
        "model_data_with_clusters.csv",
        index=False,
    )
    joblib.dump(pipeline, args.model_output)

    selection_plot(
        evaluation,
        selected_k,
        args.min_cluster_share,
        args.figures_dir / "kmeans_selection.png",
    )
    profile_plot(profiles, args.figures_dir / "kmeans_cluster_profiles.png")
    hourly_plot(data, args.figures_dir / "kmeans_traffic_by_hour.png")

    selected_score = float(
        evaluation.loc[evaluation["k"].eq(selected_k), "silhouette_score"].iloc[0]
    )
    lines = [
        "# K-means Cluster Interpretations",
        "",
        f"Selected **k = {selected_k}** using the highest silhouette score among "
        f"solutions where every cluster contains at least "
        f"{args.min_cluster_share:.1%} of observations.",
        "",
        f"The unconstrained silhouette winner was k = {unconstrained_k}. "
        f"The selected solution has silhouette score {selected_score:.4f} and a "
        f"smallest cluster share of {final_smallest_share:.1%}.",
        "",
        "Cluster numbers are identifiers only and do not imply an ordered risk scale.",
        "Typical hour is calculated with a circular mean from hour sine and cosine, "
        "rather than an arithmetic mean of clock hours.",
        "",
    ]
    lines.extend(
        f"- {interpret_cluster(row, args.min_cluster_share)}"
        for row in profiles.itertuples()
    )
    lines.extend([
        "",
        "These clusters are descriptive groupings and do not establish causal relationships.",
    ])
    args.report_output.write_text("\n".join(lines) + "\n", encoding="utf-8")

    LOGGER.info(
        "Selected k=%d (unconstrained winner k=%d) with minimum cluster share %.4f.",
        selected_k, unconstrained_k, final_smallest_share,
    )
    LOGGER.info("Saved stable clustering artifacts and revised figures.")


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting K-means traffic-condition clustering.")
    try:
        run(args)
    except (OSError, ValueError, pd.errors.ParserError):
        LOGGER.error("K-means workflow failed.", exc_info=True)
        return 1
    LOGGER.info("K-means workflow completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
