"""Generate global and local SHAP explanations for saved tree models."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    part3 = repository_root() / "part3_machine_learning"
    return (
        part3 / "data" / "model_data.csv",
        part3 / "models",
        part3 / "metrics",
        part3 / "figures",
        part3 / "reports" / "explainability_interpretation.md",
        part3 / "logs" / "explainability.log",
    )


def parse_arguments() -> argparse.Namespace:
    data, models, metrics, figures, report, log = default_paths()
    parser = argparse.ArgumentParser(
        description="Explain saved tree regression and classification models with SHAP."
    )
    parser.add_argument("--data", type=Path, default=data)
    parser.add_argument("--models-dir", type=Path, default=models)
    parser.add_argument("--regression-model", type=Path)
    parser.add_argument("--classification-model", type=Path)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--report-output", type=Path, default=report)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--test-share", type=float, default=0.20)
    parser.add_argument("--background-size", type=int, default=200)
    parser.add_argument("--explain-size", type=int, default=500)
    parser.add_argument("--max-display", type=int, default=14)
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


def import_shap():
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "SHAP is required. Install it with: python -m pip install shap"
        ) from exc
    return shap


def load_data(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["date_time"])
    required = {"date_time", "traffic_volume", "high_risk"}
    missing = sorted(required.difference(data.columns))
    if missing:
        raise ValueError(f"Model data is missing columns: {missing}")
    data = data.sort_values("date_time").reset_index(drop=True)
    LOGGER.info("Loaded %d observations from %s.", len(data), safe_path(path))
    return data


def final_estimator(model: Any) -> Any:
    if hasattr(model, "steps") and model.steps:
        return model.steps[-1][1]
    return model


def is_tree_estimator(estimator: Any) -> bool:
    name = estimator.__class__.__name__.lower()
    markers = ("forest", "tree", "boost", "xgb", "lgbm", "catboost")
    return any(marker in name for marker in markers)


def discover_models(
    models_dir: Path,
    regression_override: Path | None,
    classification_override: Path | None,
) -> tuple[Path, Path]:
    if regression_override and classification_override:
        return regression_override, classification_override

    candidates = sorted(models_dir.glob("*.joblib")) + sorted(models_dir.glob("*.pkl"))
    regression: list[tuple[int, Path]] = []
    classification: list[tuple[int, Path]] = []
    for path in candidates:
        lower = path.name.lower()
        if any(skip in lower for skip in ("scaler", "kmeans", "encoder")):
            continue
        try:
            model = joblib.load(path)
            estimator = final_estimator(model)
        except Exception as exc:
            LOGGER.debug("Skipped %s: %s", safe_path(path), exc)
            continue
        if not is_tree_estimator(estimator):
            continue
        score_reg = sum(word in lower for word in ("regression", "regressor", "traffic"))
        score_clf = sum(word in lower for word in ("classification", "classifier", "risk"))
        if hasattr(model, "predict_proba") or hasattr(estimator, "predict_proba"):
            classification.append((score_clf, path))
        else:
            regression.append((score_reg, path))

    regression_path = regression_override or (
        sorted(regression, key=lambda item: (-item[0], item[1].name))[0][1]
        if regression else None
    )
    classification_path = classification_override or (
        sorted(classification, key=lambda item: (-item[0], item[1].name))[0][1]
        if classification else None
    )
    if regression_path is None or classification_path is None:
        raise FileNotFoundError(
            "Could not identify both saved tree models. Pass --regression-model and "
            "--classification-model explicitly."
        )
    return regression_path, classification_path


def model_features(model: Any, data: pd.DataFrame, target: str) -> list[str]:
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        features = [str(value) for value in names]
    else:
        excluded = {
            "date_time", target, "traffic_volume" if target == "high_risk" else "high_risk",
            "congestion_category", "cluster",
        }
        features = [
            column for column in data.select_dtypes(include=[np.number]).columns
            if column not in excluded
        ]
    missing = sorted(set(features).difference(data.columns))
    if missing:
        raise ValueError(f"Model features are missing from data: {missing}")
    return features


def split_train_test(data: pd.DataFrame, test_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 < test_share < 1:
        raise ValueError("--test-share must be between 0 and 1.")
    split = int(len(data) * (1 - test_share))
    if split <= 0 or split >= len(data):
        raise ValueError("Chronological split produced an empty partition.")
    return data.iloc[:split].copy(), data.iloc[split:].copy()


def transform_for_estimator(
    model: Any, frame: pd.DataFrame
) -> tuple[Any, np.ndarray, list[str]]:
    if hasattr(model, "steps") and len(model.steps) > 1:
        transformer = model[:-1]
        estimator = model.steps[-1][1]
        transformed = transformer.transform(frame)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        try:
            names = [str(value) for value in transformer.get_feature_names_out()]
        except Exception:
            names = [f"feature_{index}" for index in range(np.asarray(transformed).shape[1])]
        return estimator, np.asarray(transformed), names
    estimator = model
    return estimator, frame.to_numpy(), [str(column) for column in frame.columns]


def sample_rows(array: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size <= 0:
        raise ValueError("Sample sizes must be positive.")
    if len(array) <= size:
        return array.copy()
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(array), size=size, replace=False))
    return array[indices]


def normalize_explanation(shap, explanation: Any, output_index: int | None = None):
    values = np.asarray(explanation.values)
    base_values = np.asarray(explanation.base_values)
    data = np.asarray(explanation.data)
    if values.ndim == 3:
        index = output_index if output_index is not None else values.shape[2] - 1
        values = values[:, :, index]
        if base_values.ndim == 2:
            base_values = base_values[:, index]
        elif base_values.ndim == 1 and len(base_values) > 1:
            base_values = np.repeat(base_values[index], len(values))
    if base_values.ndim == 0:
        base_values = np.repeat(float(base_values), len(values))
    return shap.Explanation(
        values=values,
        base_values=base_values,
        data=data,
        feature_names=explanation.feature_names,
    )


def explain_regression(shap, model: Any, background: np.ndarray, explained: np.ndarray, names: list[str]):
    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output="raw",
        feature_names=names,
    )
    return normalize_explanation(shap, explainer(explained, check_additivity=False))


def explain_classification(shap, model: Any, background: np.ndarray, explained: np.ndarray, names: list[str]):
    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
        model_output="probability",
        feature_names=names,
    )
    raw = explainer(explained, check_additivity=False)
    classes = list(getattr(model, "classes_", [0, 1]))
    positive_index = classes.index(1) if 1 in classes else len(classes) - 1
    return normalize_explanation(shap, raw, positive_index)


def importance_table(explanation: Any) -> pd.DataFrame:
    mean_abs = np.abs(explanation.values).mean(axis=0)
    mean_signed = explanation.values.mean(axis=0)
    return pd.DataFrame({
        "feature": explanation.feature_names,
        "mean_absolute_shap": mean_abs,
        "mean_signed_shap": mean_signed,
    }).sort_values("mean_absolute_shap", ascending=False).reset_index(drop=True)


def local_table(explanation: Any, index: int, prediction: float, output_name: str) -> pd.DataFrame:
    values = np.asarray(explanation.values[index])
    data = np.asarray(explanation.data[index])
    base = float(np.asarray(explanation.base_values[index]).reshape(-1)[0])
    table = pd.DataFrame({
        "feature": explanation.feature_names,
        "feature_value": data,
        "shap_contribution": values,
        "absolute_contribution": np.abs(values),
    }).sort_values("absolute_contribution", ascending=False)
    table["base_value"] = base
    table[output_name] = prediction
    table["reconstructed_output"] = base + values.sum()
    return table.reset_index(drop=True)


def save_global_plots(shap, explanation: Any, prefix: str, figures_dir: Path, max_display: int) -> None:
    plt.figure()
    shap.plots.bar(explanation, max_display=max_display, show=False)
    plt.title(f"{prefix.title()} SHAP Global Importance")
    plt.tight_layout()
    plt.savefig(figures_dir / f"{prefix}_shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title(f"{prefix.title()} SHAP Value Distribution")
    plt.tight_layout()
    plt.savefig(figures_dir / f"{prefix}_shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()


def save_waterfall(shap, explanation: Any, index: int, prefix: str, output: Path, max_display: int) -> None:
    plt.figure()
    shap.plots.waterfall(explanation[index], max_display=max_display, show=False)
    plt.title(f"{prefix.title()} Local SHAP Explanation")
    plt.tight_layout()
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.close()


def run(args: argparse.Namespace) -> None:
    shap = import_shap()
    data = load_data(args.data)
    regression_path, classification_path = discover_models(
        args.models_dir, args.regression_model, args.classification_model
    )
    LOGGER.info("Regression model: %s.", safe_path(regression_path))
    LOGGER.info("Classification model: %s.", safe_path(classification_path))

    regression_model = joblib.load(regression_path)
    classification_model = joblib.load(classification_path)
    train, test = split_train_test(data, args.test_share)

    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)

    summaries = []
    for task, model, target in (
        ("regression", regression_model, "traffic_volume"),
        ("classification", classification_model, "high_risk"),
    ):
        features = model_features(model, data, target)
        x_train = train[features]
        x_test = test[features]
        estimator, train_array, names = transform_for_estimator(model, x_train)
        _, test_array, test_names = transform_for_estimator(model, x_test)
        if names != test_names:
            raise ValueError(f"{task.title()} transformed feature names changed between partitions.")
        if not is_tree_estimator(estimator):
            raise TypeError(f"{task.title()} final estimator is not a supported tree model.")

        background = sample_rows(train_array, args.background_size, RANDOM_STATE)
        explained_array = sample_rows(test_array, args.explain_size, RANDOM_STATE + 1)
        LOGGER.info(
            "%s explanation: %d background rows, %d explained rows, %d features.",
            task.title(), len(background), len(explained_array), len(names),
        )

        if task == "regression":
            explanation = explain_regression(
                shap, estimator, background, explained_array, names
            )
            predictions = estimator.predict(explained_array)
            actual_pool = test[target].to_numpy()
            # Select the largest-error explained row using nearest transformed-row indices.
            local_index = int(np.argmax(np.abs(predictions - np.median(actual_pool))))
            output_name = "model_prediction"
            prediction = float(predictions[local_index])
        else:
            explanation = explain_classification(
                shap, estimator, background, explained_array, names
            )
            probabilities = estimator.predict_proba(explained_array)
            classes = list(getattr(estimator, "classes_", [0, 1]))
            positive_index = classes.index(1) if 1 in classes else probabilities.shape[1] - 1
            positive_probability = probabilities[:, positive_index]
            local_index = int(np.argmax(positive_probability))
            output_name = "positive_class_probability"
            prediction = float(positive_probability[local_index])

        importance = importance_table(explanation)
        local = local_table(explanation, local_index, prediction, output_name)
        importance.to_csv(args.metrics_dir / f"{task}_shap_importance.csv", index=False)
        local.to_csv(args.metrics_dir / f"{task}_local_explanation.csv", index=False)
        save_global_plots(shap, explanation, task, args.figures_dir, args.max_display)
        save_waterfall(
            shap,
            explanation,
            local_index,
            task,
            args.figures_dir / f"{task}_shap_waterfall.png",
            args.max_display,
        )

        reconstruction_error = abs(
            float(local["reconstructed_output"].iloc[0]) - prediction
        )
        summaries.append({
            "task": task,
            "model_file": regression_path.name if task == "regression" else classification_path.name,
            "estimator": estimator.__class__.__name__,
            "original_features": len(features),
            "transformed_features": len(names),
            "background_rows": len(background),
            "explained_rows": len(explained_array),
            "local_output": prediction,
            "local_reconstruction_error": reconstruction_error,
            "top_feature": importance.iloc[0]["feature"],
            "top_mean_absolute_shap": importance.iloc[0]["mean_absolute_shap"],
        })

    summary = pd.DataFrame(summaries)
    summary.to_csv(args.metrics_dir / "explainability_summary.csv", index=False)

    lines = [
        "# Explainable-AI Interpretation",
        "",
        "SHAP explanations were generated for the saved tree regression and classification models using a reproducible training-background sample and test explanation sample.",
        "",
    ]
    for row in summary.itertuples():
        lines.extend([
            f"## {row.task.title()}",
            "",
            f"- Model: {row.estimator} from `{row.model_file}`.",
            f"- Explained rows: {row.explained_rows:,}; background rows: {row.background_rows:,}.",
            f"- Highest global mean absolute SHAP feature: `{row.top_feature}` ({row.top_mean_absolute_shap:.6f}).",
            f"- Local explanation reconstruction difference: {row.local_reconstruction_error:.8f}.",
            "",
        ])
    lines.extend([
        "## Interpretation boundary",
        "",
        "SHAP values explain how the fitted models allocated prediction differences relative to their background values under the selected explainer assumptions. They do not establish causal relationships. The classification target `high_risk` is a synthetic project proxy and is not an observed collision or safety outcome.",
    ])
    args.report_output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOGGER.info("Saved SHAP metrics, figures, report, and summary.")


def main() -> int:
    args = parse_arguments()
    configure_logging(args.log_file, args.debug)
    LOGGER.info("Starting tree-model explainability workflow.")
    try:
        run(args)
    except (OSError, ValueError, TypeError, ImportError, pd.errors.ParserError):
        LOGGER.error("Explainability workflow failed.", exc_info=True)
        return 1
    LOGGER.info("Explainability workflow completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
