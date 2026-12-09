"""Train and evaluate baseline and ensemble traffic-volume regressors."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)
DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
RANDOM_STATE = 42


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    root = repository_root()
    part3 = root / "part3_machine_learning"
    return (
        part3 / "data" / "train_data.csv",
        part3 / "data" / "test_data.csv",
        part3 / "data" / "feature_manifest.json",
        part3 / "models",
        part3 / "metrics",
        part3 / "figures",
        part3 / "logs" / "regression_training.log",
    )


def parse_arguments() -> argparse.Namespace:
    train, test, manifest, models, metrics, figures, log = default_paths()
    parser = argparse.ArgumentParser(description="Train Part 3 traffic-volume regression models.")
    parser.add_argument("--train", type=Path, default=train)
    parser.add_argument("--test", type=Path, default=test)
    parser.add_argument("--manifest", type=Path, default=manifest)
    parser.add_argument("--models-dir", type=Path, default=models)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=18)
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
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    LOGGER.setLevel(level); LOGGER.handlers.clear(); LOGGER.propagate = False
    for handler in (logging.StreamHandler(), logging.FileHandler(path, mode="w", encoding="utf-8")):
        handler.setLevel(level); handler.setFormatter(formatter); LOGGER.addHandler(handler)


def load_inputs(train_path: Path, test_path: Path, manifest_path: Path):
    try:
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load regression inputs.", exc_info=True)
        raise
    predictors = manifest.get("common_predictors", [])
    target = manifest.get("targets", {}).get("regression")
    if not predictors or target != "traffic_volume":
        raise ValueError("Manifest does not define the expected regression target and predictors.")
    required = set(predictors + [target, "date_time"])
    for name, frame in (("train", train), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing: raise ValueError(f"{name} data is missing columns: {missing}")
        if frame[predictors + [target]].isna().any().any():
            raise ValueError(f"{name} data contains missing predictor or target values.")
    LOGGER.info("Loaded regression data: train=%d rows, test=%d rows, predictors=%d.", len(train), len(test), len(predictors))
    return train, test, manifest, predictors, target


def build_models(trees: int, max_depth: int):
    if trees <= 0: raise ValueError("--trees must be greater than zero.")
    if max_depth <= 0: raise ValueError("--max-depth must be greater than zero.")
    return {
        "linear_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=trees, max_depth=max_depth, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def evaluate(name: str, model, x_train, y_train, x_test, y_test):
    LOGGER.info("Training regression model: %s.", name)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {
        "model": name,
        "mae": float(mean_absolute_error(y_test, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predicted))),
        "r2": float(r2_score(y_test, predicted)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    LOGGER.info("%s metrics: MAE=%.4f, RMSE=%.4f, R2=%.6f.", name, metrics["mae"], metrics["rmse"], metrics["r2"])
    return model, predicted, metrics


def save_actual_predicted(predictions: pd.DataFrame, output: Path) -> None:
    models = predictions["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6.3 * len(models), 5.2), squeeze=False)
    low = float(min(predictions["actual"].min(), predictions["predicted"].min()))
    high = float(max(predictions["actual"].max(), predictions["predicted"].max()))
    for ax, name in zip(axes[0], models):
        subset = predictions.loc[predictions["model"].eq(name)]
        ax.scatter(subset["actual"], subset["predicted"], s=10, alpha=.3)
        ax.plot([low, high], [low, high], linestyle="--", linewidth=1.5)
        ax.set(title=name.replace("_", " ").title(), xlabel="Actual traffic volume", ylabel="Predicted traffic volume")
        ax.grid(alpha=.2)
    fig.suptitle("Regression: Actual versus Predicted Traffic Volume")
    fig.tight_layout(); fig.savefig(output, dpi=150, bbox_inches="tight"); plt.close(fig)


def save_residuals(predictions: pd.DataFrame, output: Path) -> None:
    models = predictions["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(6.3 * len(models), 5.2), squeeze=False)
    for ax, name in zip(axes[0], models):
        subset = predictions.loc[predictions["model"].eq(name)]
        residual = subset["actual"] - subset["predicted"]
        ax.scatter(subset["predicted"], residual, s=10, alpha=.3)
        ax.axhline(0, linestyle="--", linewidth=1.5)
        ax.set(title=name.replace("_", " ").title(), xlabel="Predicted traffic volume", ylabel="Residual (actual - predicted)")
        ax.grid(alpha=.2)
    fig.suptitle("Regression Residual Diagnostics")
    fig.tight_layout(); fig.savefig(output, dpi=150, bbox_inches="tight"); plt.close(fig)


def run(args: argparse.Namespace) -> None:
    train, test, _, predictors, target = load_inputs(args.train, args.test, args.manifest)
    x_train, y_train = train[predictors], train[target]
    x_test, y_test = test[predictors], test[target]
    args.models_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, prediction_frames = [], []
    for name, candidate in build_models(args.trees, args.max_depth).items():
        model, predicted, row = evaluate(name, candidate, x_train, y_train, x_test, y_test)
        model_path = args.models_dir / f"{name}.joblib"
        joblib.dump(model, model_path); LOGGER.info("Saved model to %s.", safe_path(model_path))
        metric_rows.append(row)
        prediction_frames.append(pd.DataFrame({
            "date_time": test["date_time"], "model": name,
            "actual": y_test.to_numpy(), "predicted": predicted,
            "residual": y_test.to_numpy() - predicted,
        }))
    metrics = pd.DataFrame(metric_rows).sort_values("mae").reset_index(drop=True)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics_path = args.metrics_dir / "regression_metrics.csv"
    predictions_path = args.metrics_dir / "regression_predictions.csv"
    metrics.to_csv(metrics_path, index=False); predictions.to_csv(predictions_path, index=False)
    actual_path = args.figures_dir / "regression_actual_vs_predicted.png"
    residual_path = args.figures_dir / "regression_residuals.png"
    save_actual_predicted(predictions, actual_path); save_residuals(predictions, residual_path)
    LOGGER.info("Best regression model by MAE: %s.", metrics.iloc[0]["model"])
    LOGGER.info("Saved regression metrics, predictions, and 2 figures.")


def main() -> int:
    args = parse_arguments(); configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting supervised regression training.")
    try: run(args)
    except (OSError, ValueError, json.JSONDecodeError, pd.errors.ParserError):
        LOGGER.error("Regression training failed.", exc_info=True); return 1
    LOGGER.info("Supervised regression training completed successfully."); return 0


if __name__ == "__main__": sys.exit(main())
