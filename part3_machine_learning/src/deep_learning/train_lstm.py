"""Train a chronological LSTM forecaster for next-hour traffic volume."""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42
TARGET = "traffic_volume"
DEFAULT_FEATURES = [
    "traffic_volume",
    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour_sin",
    "hour_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
    "is_low_visibility",
    "is_severe_weather",
    "has_precipitation",
]


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    part3 = repository_root() / "part3_machine_learning"
    return (
        part3 / "data" / "model_data.csv",
        part3 / "models" / "lstm_traffic_forecaster.keras",
        part3 / "models" / "lstm_feature_scaler.joblib",
        part3 / "models" / "lstm_target_scaler.joblib",
        part3 / "metrics",
        part3 / "figures",
        part3 / "reports" / "lstm_interpretation.md",
        part3 / "logs" / "lstm_training.log",
    )


def parse_arguments() -> argparse.Namespace:
    (
        data, model, feature_scaler, target_scaler, metrics, figures, report, log
    ) = default_paths()
    parser = argparse.ArgumentParser(
        description="Train and evaluate an LSTM next-hour traffic-volume forecaster."
    )
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--model-output", type=Path, default=model)
    parser.add_argument("--feature-scaler-output", type=Path, default=feature_scaler)
    parser.add_argument("--target-scaler-output", type=Path, default=target_scaler)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--report-output", type=Path, default=report)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--lookback", type=int, default=24)
    parser.add_argument("--train-share", type=float, default=0.70)
    parser.add_argument("--validation-share", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--patience", type=int, default=8)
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


def import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required. Install it in the active environment with: "
            "python -m pip install tensorflow"
        ) from exc
    return tf


def set_reproducibility(tf) -> None:
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.keras.utils.set_random_seed(RANDOM_STATE)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        LOGGER.warning("TensorFlow deterministic operations could not be enabled.")


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date_time"])
    required = {"date_time", TARGET}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Model data is missing columns: {missing}")
    data = data.sort_values("date_time").reset_index(drop=True)
    if data["date_time"].duplicated().any():
        raise ValueError("date_time contains duplicates; sequence order is ambiguous.")
    if data[TARGET].isna().any():
        raise ValueError("traffic_volume contains missing values.")
    LOGGER.info("Loaded %d chronological observations from %s.", len(data), safe_path(path))
    return data


def select_features(data: pd.DataFrame) -> list[str]:
    features = [column for column in DEFAULT_FEATURES if column in data.columns]
    if TARGET not in features:
        features.insert(0, TARGET)
    if len(features) < 4:
        raise ValueError(
            "Too few LSTM features are available. Expected traffic volume plus "
            "time/weather predictors."
        )
    if data[features].isna().any().any():
        missing = data[features].columns[data[features].isna().any()].tolist()
        raise ValueError(f"LSTM features contain missing values: {missing}")
    LOGGER.info("Using %d sequence features.", len(features))
    LOGGER.debug("Sequence features: %s", features)
    return features


def chronological_partitions(
    data: pd.DataFrame, train_share: float, validation_share: float, lookback: int
) -> dict[str, pd.DataFrame]:
    if not 0 < train_share < 1:
        raise ValueError("--train-share must be between 0 and 1.")
    if not 0 < validation_share < 1:
        raise ValueError("--validation-share must be between 0 and 1.")
    if train_share + validation_share >= 1:
        raise ValueError("Training and validation shares must sum to less than 1.")
    if lookback < 2:
        raise ValueError("--lookback must be at least 2.")

    count = len(data)
    train_end = int(count * train_share)
    validation_end = int(count * (train_share + validation_share))
    partitions = {
        "train": data.iloc[:train_end].copy(),
        "validation": data.iloc[train_end:validation_end].copy(),
        "test": data.iloc[validation_end:].copy(),
    }
    for name, partition in partitions.items():
        if len(partition) <= lookback:
            raise ValueError(
                f"The {name} partition has {len(partition)} rows, which is not "
                f"enough for lookback={lookback}."
            )
        LOGGER.info(
            "%s partition: %d rows from %s to %s.",
            name.title(), len(partition), partition["date_time"].min(),
            partition["date_time"].max(),
        )
    return partitions


def fit_scalers(
    train: pd.DataFrame, features: list[str]
) -> tuple[StandardScaler, StandardScaler]:
    feature_scaler = StandardScaler().fit(train[features])
    target_scaler = StandardScaler().fit(train[[TARGET]])
    return feature_scaler, target_scaler


def make_sequences(
    partition: pd.DataFrame,
    features: list[str],
    feature_scaler: StandardScaler,
    target_scaler: StandardScaler,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Create sequences entirely within one chronological partition."""
    scaled_features = feature_scaler.transform(partition[features]).astype(np.float32)
    scaled_target = target_scaler.transform(partition[[TARGET]]).ravel().astype(np.float32)
    raw_target = partition[TARGET].to_numpy(dtype=np.float32)
    timestamps = partition["date_time"].to_numpy()

    sample_count = len(partition) - lookback
    x = np.empty((sample_count, lookback, len(features)), dtype=np.float32)
    y = np.empty(sample_count, dtype=np.float32)
    rows = []
    for index in range(sample_count):
        target_index = index + lookback
        x[index] = scaled_features[index:target_index]
        y[index] = scaled_target[target_index]
        seasonal_index = target_index - 24
        rows.append({
            "date_time": timestamps[target_index],
            "actual": float(raw_target[target_index]),
            "persistence_prediction": float(raw_target[target_index - 1]),
            "seasonal_naive_prediction": (
                float(raw_target[seasonal_index]) if seasonal_index >= 0 else np.nan
            ),
        })
    return x, y, pd.DataFrame(rows)


def build_model(tf, lookback: int, feature_count: int, args: argparse.Namespace):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(lookback, feature_count)),
        tf.keras.layers.LSTM(args.units, return_sequences=True),
        tf.keras.layers.Dropout(args.dropout),
        tf.keras.layers.LSTM(max(args.units // 2, 16)),
        tf.keras.layers.Dropout(args.dropout),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def evaluate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, column in (
        ("lstm", "lstm_prediction"),
        ("persistence", "persistence_prediction"),
        ("seasonal_naive_24h", "seasonal_naive_prediction"),
    ):
        valid = predictions[["actual", column]].dropna()
        values = regression_metrics(valid["actual"].to_numpy(), valid[column].to_numpy())
        rows.append({"model": model_name, "observations": len(valid), **values})
    return pd.DataFrame(rows)


def save_training_history(history: dict[str, list[float]], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(history["loss"], label="Training")
    axes[0].plot(history["val_loss"], label="Validation")
    axes[0].set(title="LSTM Loss History", xlabel="Epoch", ylabel="MSE")
    axes[0].legend()
    axes[1].plot(history["mae"], label="Training")
    axes[1].plot(history["val_mae"], label="Validation")
    axes[1].set(title="LSTM MAE History (scaled target)", xlabel="Epoch", ylabel="MAE")
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_actual_predicted(predictions: pd.DataFrame, metrics: pd.DataFrame, output: Path) -> None:
    model_metrics = metrics.loc[metrics["model"].eq("lstm")].iloc[0]
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(predictions["actual"], predictions["lstm_prediction"], s=10, alpha=0.35)
    minimum = float(min(predictions["actual"].min(), predictions["lstm_prediction"].min()))
    maximum = float(max(predictions["actual"].max(), predictions["lstm_prediction"].max()))
    axis.plot([minimum, maximum], [minimum, maximum], linestyle="--", color="black")
    axis.set(
        title=(
            f"LSTM Actual vs Predicted | MAE={model_metrics.mae:,.2f}, "
            f"R²={model_metrics.r2:.4f}"
        ),
        xlabel="Actual traffic volume",
        ylabel="Predicted traffic volume",
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_forecast_timeline(predictions: pd.DataFrame, output: Path) -> None:
    tail = predictions.tail(min(336, len(predictions)))
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(tail["date_time"], tail["actual"], label="Actual", linewidth=1.5)
    axis.plot(tail["date_time"], tail["lstm_prediction"], label="LSTM", linewidth=1.2)
    axis.plot(
        tail["date_time"], tail["persistence_prediction"],
        label="Persistence", linewidth=1.0, alpha=0.8,
    )
    axis.set(
        title="Traffic Forecast Timeline (Latest Test Observations)",
        xlabel="Prediction time",
        ylabel="Traffic volume",
    )
    axis.legend()
    axis.grid(alpha=0.2)
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def save_residuals(predictions: pd.DataFrame, output: Path) -> None:
    residuals = predictions["actual"] - predictions["lstm_prediction"]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(predictions["lstm_prediction"], residuals, s=10, alpha=0.35)
    axes[0].axhline(0, linestyle="--", color="black")
    axes[0].set(
        title="LSTM Residuals",
        xlabel="Predicted traffic volume",
        ylabel="Actual - predicted",
    )
    axes[1].hist(residuals, bins=50)
    axes[1].axvline(0, linestyle="--", color="black")
    axes[1].set(title="LSTM Residual Distribution", xlabel="Residual", ylabel="Count")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)


def write_report(
    args: argparse.Namespace,
    features: list[str],
    partitions: dict[str, pd.DataFrame],
    metrics: pd.DataFrame,
    epochs_run: int,
) -> None:
    lstm = metrics.loc[metrics["model"].eq("lstm")].iloc[0]
    persistence = metrics.loc[metrics["model"].eq("persistence")].iloc[0]
    improvement = 1 - lstm.mae / persistence.mae
    lines = [
        "# LSTM Traffic-Forecasting Interpretation",
        "",
        f"The model uses a {args.lookback}-observation lookback window to predict the next traffic volume.",
        f"Training completed after {epochs_run} epoch(s), with early stopping based on validation loss.",
        "",
        "## Chronological partitions",
        "",
    ]
    for name, partition in partitions.items():
        lines.append(
            f"- {name.title()}: {len(partition):,} rows from "
            f"{partition['date_time'].min()} to {partition['date_time'].max()}."
        )
    lines.extend([
        "",
        "## Test metrics",
        "",
        f"- LSTM: MAE {lstm.mae:,.2f}, RMSE {lstm.rmse:,.2f}, R² {lstm.r2:.4f}.",
        f"- Persistence: MAE {persistence.mae:,.2f}, RMSE {persistence.rmse:,.2f}, R² {persistence.r2:.4f}.",
        f"- LSTM MAE change versus persistence: {improvement:.1%} improvement.",
        "",
        "## Features",
        "",
        ", ".join(features),
        "",
        "## Limitations",
        "",
        "The evaluation uses a later chronological holdout and does not demonstrate performance on other roads or future data regimes. The model describes predictive associations and does not establish causality. Retraining must refit scalers using training data only.",
    ])
    args.report_output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    tf = import_tensorflow()
    set_reproducibility(tf)
    data = load_data(args.data)
    features = select_features(data)
    partitions = chronological_partitions(
        data, args.train_share, args.validation_share, args.lookback
    )
    feature_scaler, target_scaler = fit_scalers(partitions["train"], features)

    sequence_data = {}
    for name, partition in partitions.items():
        sequence_data[name] = make_sequences(
            partition, features, feature_scaler, target_scaler, args.lookback
        )
        LOGGER.info("%s sequences: %d.", name.title(), len(sequence_data[name][0]))

    x_train, y_train, _ = sequence_data["train"]
    x_validation, y_validation, _ = sequence_data["validation"]
    x_test, _, prediction_rows = sequence_data["test"]

    for path in (
        args.model_output.parent,
        args.feature_scaler_output.parent,
        args.target_scaler_output.parent,
        args.metrics_dir,
        args.figures_dir,
        args.report_output.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)

    model = build_model(tf, args.lookback, len(features), args)
    LOGGER.info("LSTM parameters: %d.", model.count_params())
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            mode="min",
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=args.model_output,
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=max(2, args.patience // 2),
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(
            args.metrics_dir / "lstm_epoch_history.csv"
        ),
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=args.epochs,
        batch_size=args.batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=2,
    )

    best_model = tf.keras.models.load_model(args.model_output)
    scaled_prediction = best_model.predict(x_test, verbose=0).reshape(-1, 1)
    prediction_rows["lstm_prediction"] = target_scaler.inverse_transform(
        scaled_prediction
    ).ravel()
    prediction_rows["residual"] = (
        prediction_rows["actual"] - prediction_rows["lstm_prediction"]
    )
    prediction_rows["absolute_error"] = prediction_rows["residual"].abs()

    metrics = evaluate_predictions(prediction_rows)
    metrics["lookback"] = args.lookback
    metrics["train_rows"] = len(partitions["train"])
    metrics["validation_rows"] = len(partitions["validation"])
    metrics["test_rows"] = len(partitions["test"])
    metrics["epochs_run"] = len(history.history["loss"])

    joblib.dump(feature_scaler, args.feature_scaler_output)
    joblib.dump(target_scaler, args.target_scaler_output)
    (args.metrics_dir / "lstm_feature_order.json").write_text(
        json.dumps({"features": features, "lookback": args.lookback}, indent=2) + "\n",
        encoding="utf-8",
    )
    metrics.to_csv(args.metrics_dir / "lstm_metrics.csv", index=False)
    prediction_rows.to_csv(args.metrics_dir / "lstm_predictions.csv", index=False)

    save_training_history(history.history, args.figures_dir / "lstm_training_history.png")
    save_actual_predicted(
        prediction_rows, metrics, args.figures_dir / "lstm_actual_vs_predicted.png"
    )
    save_forecast_timeline(
        prediction_rows, args.figures_dir / "lstm_forecast_timeline.png"
    )
    save_residuals(prediction_rows, args.figures_dir / "lstm_residuals.png")
    write_report(
        args, features, partitions, metrics, len(history.history["loss"])
    )

    lstm = metrics.loc[metrics["model"].eq("lstm")].iloc[0]
    LOGGER.info(
        "LSTM test metrics: MAE=%.2f RMSE=%.2f R2=%.4f.",
        lstm.mae, lstm.rmse, lstm.r2,
    )
    LOGGER.info("Saved LSTM model and evaluation artifacts.")


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting LSTM traffic-volume forecasting workflow.")
    try:
        run(args)
    except (OSError, ValueError, ImportError, pd.errors.ParserError):
        LOGGER.error("LSTM workflow failed.", exc_info=True)
        return 1
    LOGGER.info("LSTM workflow completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
