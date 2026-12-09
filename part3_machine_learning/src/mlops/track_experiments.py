"""Register completed Part 3 results in a local MLflow tracking store.

This script does not retrain models. It reads saved metrics and artifacts, creates
MLflow runs for completed experiments, stores run metadata in
part3_machine_learning/mlflow/mlflow.db, stores artifacts under
part3_machine_learning/mlflow/artifacts, and writes a portable experiment registry
under part3_machine_learning/metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

LOGGER = logging.getLogger(__name__)
PROJECT_TAG = "smart-city-traffic-capstone"
PROXY_WARNING = (
    "high_risk is a synthetic proxy for classification demonstration, not an "
    "observed accident or safety outcome."
)


@dataclass
class RunSpec:
    experiment: str
    run_name: str
    task: str
    method: str
    parameters: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    artifacts: list[Path] = field(default_factory=list)
    primary_metric: str = ""
    primary_value: float | None = None
    notes: str = ""


def part3_root() -> Path:
    """Return the Part 3 folder containing this script."""
    script_path = Path(__file__).resolve()

    # Expected location:
    # part3_machine_learning/src/mlops/track_experiments.py
    resolved_part3 = script_path.parents[2]

    if resolved_part3.name != "part3_machine_learning":
        raise RuntimeError(
            "track_experiments.py must be located at "
            "part3_machine_learning/src/mlops/track_experiments.py. "
            f"Resolved script location: {script_path}"
        )

    return resolved_part3


def repository_root() -> Path:
    """Return the repository folder above part3_machine_learning."""
    return part3_root().parent

def parse_arguments() -> argparse.Namespace:
    root = part3_root()
    parser = argparse.ArgumentParser(
        description="Register completed Part 3 experiment results with MLflow."
    )
    parser.add_argument(
        "--backend-db", type=Path,
        default=root / "mlflow" / "mlflow.db",
        help=(
            "SQLite MLflow backend database "
            "(default: part3_machine_learning/mlflow/mlflow.db)."
        ),
    )
    parser.add_argument(
        "--artifact-dir", type=Path,
        default=root / "mlflow" / "artifacts",
        help=(
            "Root directory for MLflow run artifacts "
            "(default: part3_machine_learning/mlflow/artifacts)."
        ),
    )
    parser.add_argument(
        "--registry-output", type=Path,
        default=root / "metrics" / "experiment_registry.csv",
    )
    parser.add_argument(
        "--log-file", type=Path, default=root / "logs" / "mlflow_tracking.log"
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Create new runs even when a matching registry key already exists.",
    )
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


def import_mlflow():
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(
            "MLflow is required. Install it in the active environment with: "
            "python -m pip install mlflow"
        ) from exc
    return mlflow


def safe_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:
        return path.name


def directory_uri(path: Path) -> str:
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve().as_uri()


def sqlite_uri(path: Path) -> str:
    """Return a cross-platform SQLAlchemy SQLite URI."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.resolve().as_posix()}"


def clean_name(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def numeric_metrics(row: pd.Series, excluded: Iterable[str] = ()) -> dict[str, float]:
    blocked = set(excluded)
    result: dict[str, float] = {}
    for key, value in row.items():
        if key in blocked or isinstance(value, bool):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result[clean_name(key)] = number
    return result


def first_existing(*paths: Path) -> Path | None:
    return next((path for path in paths if path.is_file()), None)


def existing_paths(paths: Iterable[Path | None]) -> list[Path]:
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path is not None and path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                unique.append(path)
                seen.add(resolved)
    return unique


def registry_key(spec: RunSpec) -> str:
    payload = json.dumps(
        {
            "experiment": spec.experiment,
            "run_name": spec.run_name,
            "task": spec.task,
            "method": spec.method,
            "parameters": spec.parameters,
            "metrics": spec.metrics,
            "artifacts": [safe_path(path) for path in spec.artifacts],
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        LOGGER.warning("Metrics file not found: %s.", safe_path(path))
        return None
    frame = pd.read_csv(path)
    LOGGER.info("Loaded %s with %d rows.", safe_path(path), len(frame))
    return frame


def supervised_specs(root: Path) -> list[RunSpec]:
    metrics_dir, models, figures, reports, logs = (
        root / "metrics", root / "models", root / "figures", root / "reports", root / "logs"
    )
    specs: list[RunSpec] = []

    regression_path = metrics_dir / "regression_metrics.csv"
    frame = read_csv_if_exists(regression_path)
    if frame is not None:
        name_column = next((c for c in ("model", "model_name", "algorithm") if c in frame), None)
        for index, row in frame.iterrows():
            method = clean_name(row[name_column]) if name_column else f"regression_{index + 1}"
            values = numeric_metrics(row, excluded=[name_column] if name_column else [])
            primary = "r2" if "r2" in values else ("mae" if "mae" in values else next(iter(values), ""))
            model_file = first_existing(
                models / f"{method}.joblib", models / f"{method}.pkl"
            )
            specs.append(RunSpec(
                experiment="smart-city-regression",
                run_name=method,
                task="traffic_volume_regression",
                method=method,
                parameters={"split_strategy": "chronological_holdout"},
                metrics=values,
                artifacts=existing_paths([
                    regression_path, model_file,
                    figures / "regression_model_comparison.png",
                    figures / "regression_actual_vs_predicted.png",
                    figures / "regression_residuals.png",
                    reports / "regression_interpretation.md",
                    logs / "regression_training.log",
                ]),
                primary_metric=primary,
                primary_value=values.get(primary),
            ))

    classification_path = metrics_dir / "classification_metrics.csv"
    frame = read_csv_if_exists(classification_path)
    if frame is not None:
        name_column = next((c for c in ("model", "model_name", "algorithm") if c in frame), None)
        for index, row in frame.iterrows():
            method = clean_name(row[name_column]) if name_column else f"classification_{index + 1}"
            values = numeric_metrics(row, excluded=[name_column] if name_column else [])
            primary = "f1" if "f1" in values else ("roc_auc" if "roc_auc" in values else next(iter(values), ""))
            model_file = first_existing(
                models / f"{method}.joblib", models / f"{method}.pkl"
            )
            specs.append(RunSpec(
                experiment="smart-city-classification",
                run_name=method,
                task="proxy_high_risk_classification",
                method=method,
                parameters={
                    "target": "high_risk",
                    "split_strategy": "chronological_holdout",
                    "target_type": "synthetic_proxy",
                },
                metrics=values,
                artifacts=existing_paths([
                    classification_path, model_file,
                    figures / "classification_model_comparison.png",
                    figures / "classification_confusion_matrix.png",
                    figures / "classification_roc_curve.png",
                    figures / "classification_precision_recall_curve.png",
                    reports / "classification_interpretation.md",
                    logs / "classification_training.log",
                ]),
                primary_metric=primary,
                primary_value=values.get(primary),
                notes=PROXY_WARNING,
            ))
    return specs


def unsupervised_specs(root: Path) -> list[RunSpec]:
    metrics, models, figures, reports, logs = (
        root / "metrics", root / "models", root / "figures", root / "reports", root / "logs"
    )
    specs: list[RunSpec] = []
    kmeans_path = metrics / "kmeans_evaluation.csv"
    frame = read_csv_if_exists(kmeans_path)
    if frame is not None and not frame.empty:
        eligible = frame.copy()
        if "eligible" in eligible:
            mask = eligible["eligible"].astype(str).str.lower().eq("true")
            if mask.any():
                eligible = eligible.loc[mask]
        if "silhouette_score" in eligible:
            row = eligible.sort_values("silhouette_score", ascending=False).iloc[0]
        else:
            row = eligible.iloc[0]
        k_value = int(row["k"]) if "k" in row else -1
        values = numeric_metrics(row, excluded=["eligible"])
        specs.append(RunSpec(
            experiment="smart-city-unsupervised",
            run_name=f"kmeans_k_{k_value}",
            task="traffic_condition_clustering",
            method="kmeans",
            parameters={"selected_k": k_value, "selection_rule": "best_eligible_silhouette"},
            metrics=values,
            artifacts=existing_paths([
                kmeans_path, metrics / "kmeans_cluster_profiles.csv",
                models / "kmeans_pipeline.joblib", figures / "kmeans_selection.png",
                figures / "kmeans_cluster_profiles.png", figures / "kmeans_traffic_by_hour.png",
                reports / "kmeans_interpretations.md", logs / "kmeans_clustering.log",
            ]),
            primary_metric="silhouette_score",
            primary_value=values.get("silhouette_score"),
        ))

    diverse = metrics / "top_diverse_congestion_rules.csv"
    frame = read_csv_if_exists(diverse)
    if frame is not None and not frame.empty:
        values = {
            "reported_rules": float(len(frame)),
            "max_lift": float(frame["lift"].max()) if "lift" in frame else 0.0,
            "mean_lift": float(frame["lift"].mean()) if "lift" in frame else 0.0,
            "max_confidence": float(frame["confidence"].max()) if "confidence" in frame else 0.0,
        }
        specs.append(RunSpec(
            experiment="smart-city-unsupervised",
            run_name="association_rule_mining",
            task="congestion_association_rules",
            method="apriori_association_rules",
            parameters={"selection": "diverse_non_redundant_congestion_rules"},
            metrics=values,
            artifacts=existing_paths([
                metrics / "frequent_itemsets.csv", metrics / "association_rules.csv",
                metrics / "top_congestion_rules.csv", metrics / "pruned_congestion_rules.csv",
                diverse, figures / "association_rules_lift.png",
                reports / "association_rule_interpretations.md", logs / "association_rules.log",
            ]),
            primary_metric="max_lift",
            primary_value=values["max_lift"],
        ))
    return specs


def deep_learning_specs(root: Path) -> list[RunSpec]:
    metrics, models, figures, reports, logs = (
        root / "metrics", root / "models", root / "figures", root / "reports", root / "logs"
    )
    path = metrics / "lstm_metrics.csv"
    frame = read_csv_if_exists(path)
    specs: list[RunSpec] = []
    if frame is None:
        return specs
    name_column = "model" if "model" in frame else None
    for index, row in frame.iterrows():
        method = clean_name(row[name_column]) if name_column else f"forecast_{index + 1}"
        values = numeric_metrics(row, excluded=[name_column] if name_column else [])
        primary = "mae" if "mae" in values else next(iter(values), "")
        artifacts = [path]
        if method == "lstm":
            artifacts.extend([
                models / "lstm_traffic_forecaster.keras",
                models / "lstm_feature_scaler.joblib", models / "lstm_target_scaler.joblib",
                metrics / "lstm_predictions.csv", metrics / "lstm_epoch_history.csv",
                metrics / "lstm_feature_order.json", figures / "lstm_training_history.png",
                figures / "lstm_actual_vs_predicted.png", figures / "lstm_forecast_timeline.png",
                figures / "lstm_residuals.png", reports / "lstm_interpretation.md",
                logs / "lstm_training.log",
            ])
        specs.append(RunSpec(
            experiment="smart-city-deep-learning",
            run_name=method,
            task="next_observation_traffic_forecasting",
            method=method,
            parameters={
                "lookback": int(row["lookback"]) if "lookback" in row else 24,
                "split_strategy": "chronological_train_validation_test",
            },
            metrics=values,
            artifacts=existing_paths(artifacts),
            primary_metric=primary,
            primary_value=values.get(primary),
        ))
    return specs


def explainability_specs(root: Path) -> list[RunSpec]:
    metrics, figures, reports, logs = root / "metrics", root / "figures", root / "reports", root / "logs"
    path = metrics / "explainability_summary.csv"
    frame = read_csv_if_exists(path)
    specs: list[RunSpec] = []
    if frame is None:
        return specs
    for index, row in frame.iterrows():
        task = clean_name(row.get("task", f"explanation_{index + 1}"))
        values = numeric_metrics(
            row,
            excluded=["task", "model_file", "estimator", "top_feature"],
        )
        prefix = "classification" if task == "classification" else "regression"
        specs.append(RunSpec(
            experiment="smart-city-explainability",
            run_name=f"{prefix}_tree_shap",
            task=f"{prefix}_model_explanation",
            method="tree_shap",
            parameters={
                "estimator": str(row.get("estimator", "unknown")),
                "model_file": str(row.get("model_file", "unknown")),
                "top_feature": str(row.get("top_feature", "unknown")),
                "output_scale": "probability" if prefix == "classification" else "traffic_volume",
            },
            metrics=values,
            artifacts=existing_paths([
                path, metrics / f"{prefix}_shap_importance.csv",
                metrics / f"{prefix}_local_explanation.csv",
                figures / f"{prefix}_shap_bar.png", figures / f"{prefix}_shap_beeswarm.png",
                figures / f"{prefix}_shap_waterfall.png",
                reports / "explainability_interpretation.md", logs / "explainability.log",
            ]),
            primary_metric="local_reconstruction_error",
            primary_value=values.get("local_reconstruction_error"),
            notes=PROXY_WARNING if prefix == "classification" else "",
        ))
    return specs


def build_specs(root: Path) -> list[RunSpec]:
    specs = [
        *supervised_specs(root),
        *unsupervised_specs(root),
        *deep_learning_specs(root),
        *explainability_specs(root),
    ]
    if not specs:
        raise FileNotFoundError("No completed experiment metrics were found.")
    return specs


def log_artifacts(mlflow, artifacts: list[Path]) -> None:
    for path in artifacts:
        category = path.parent.name
        mlflow.log_artifact(str(path), artifact_path=category)


def find_existing_run(mlflow, experiment_id: str, key: str) -> str | None:
    escaped = key.replace("'", "\\'")
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.registry_key = '{escaped}'",
        output_format="list",
        max_results=1,
    )
    return runs[0].info.run_id if runs else None


def get_or_create_experiment(mlflow, name: str, artifact_root: Path):
    """Return an experiment, creating it with an explicit artifact location."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        artifact_location = directory_uri(artifact_root / name)
        experiment_id = client.create_experiment(
            name=name,
            artifact_location=artifact_location,
            tags={"project": PROJECT_TAG},
        )
        experiment = client.get_experiment(experiment_id)
    return experiment


def register_runs(
    mlflow,
    specs: list[RunSpec],
    force: bool,
    artifact_root: Path,
) -> list[dict[str, Any]]:
    registry: list[dict[str, Any]] = []
    for spec in specs:
        experiment = get_or_create_experiment(mlflow, spec.experiment, artifact_root)
        key = registry_key(spec)
        existing = None if force else find_existing_run(mlflow, experiment.experiment_id, key)
        if existing:
            LOGGER.info("Reusing existing run %s for %s/%s.", existing, spec.experiment, spec.run_name)
            status = "existing"
            run_id = existing
        else:
            tags = {
                "project": PROJECT_TAG,
                "task": spec.task,
                "method": spec.method,
                "registry_key": key,
                "source": "saved_artifact_registration",
            }
            if spec.notes:
                tags["interpretation_boundary"] = spec.notes
            with mlflow.start_run(
                experiment_id=experiment.experiment_id,
                run_name=spec.run_name,
                tags=tags,
            ) as run:
                mlflow.log_params({key: str(value)[:500] for key, value in spec.parameters.items()})
                if spec.metrics:
                    mlflow.log_metrics(spec.metrics)
                log_artifacts(mlflow, spec.artifacts)
                run_id = run.info.run_id
            LOGGER.info("Created run %s for %s/%s.", run_id, spec.experiment, spec.run_name)
            status = "created"
        registry.append({
            "experiment": spec.experiment,
            "run_id": run_id,
            "run_name": spec.run_name,
            "task": spec.task,
            "method": spec.method,
            "primary_metric": spec.primary_metric,
            "primary_metric_value": spec.primary_value,
            "artifact_count": len(spec.artifacts),
            "status": status,
            "registry_key": key,
            "notes": spec.notes,
        })
    return registry


def run(args: argparse.Namespace) -> None:
    mlflow = import_mlflow()
    root = part3_root()
    args.registry_output.parent.mkdir(parents=True, exist_ok=True)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(sqlite_uri(args.backend_db))
    LOGGER.info(
       "Resolved Part 3 root: %s.",
       part3_root().resolve(),
    )

    LOGGER.info(
       "Resolved MLflow database: %s.",
        args.backend_db.resolve(),
    )

    LOGGER.info(
       "Resolved MLflow artifact directory: %s.",
       args.artifact_dir.resolve(),
    )

    nested_part3 = part3_root() / "part3_machine_learning"

    if args.backend_db.resolve().is_relative_to(nested_part3.resolve()):
        raise ValueError(
           "Refusing to use a nested Part 3 database path: "
           f"{args.backend_db.resolve()}"
        )
    LOGGER.info("MLflow backend database: %s.", safe_path(args.backend_db))
    LOGGER.info("MLflow artifact root: %s.", safe_path(args.artifact_dir))
    specs = build_specs(root)
    LOGGER.info("Prepared %d experiment run specifications.", len(specs))
    registry = pd.DataFrame(
        register_runs(mlflow, specs, args.force, args.artifact_dir)
    )
    registry.to_csv(args.registry_output, index=False)
    LOGGER.info("Saved experiment registry to %s.", safe_path(args.registry_output))
    LOGGER.info(
        "Tracking summary: %d runs across %d experiments.",
        len(registry), registry["experiment"].nunique(),
    )


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting MLflow registration of completed experiments.")
    try:
        run(args)
    except Exception:  # Entry point must log MLflow and database failures gracefully.
        LOGGER.error("MLflow experiment registration failed.", exc_info=True)
        return 1
    LOGGER.info("MLflow experiment registration completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
