"""Train and evaluate baseline and ensemble proxy-risk classifiers."""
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def default_paths() -> tuple[Path, ...]:
    root = repository_root(); part3 = root / "part3_machine_learning"
    return (
        part3 / "data" / "train_data.csv", part3 / "data" / "test_data.csv",
        part3 / "data" / "feature_manifest.json", part3 / "models",
        part3 / "metrics", part3 / "figures",
        part3 / "logs" / "classification_training.log",
    )


def parse_arguments() -> argparse.Namespace:
    train, test, manifest, models, metrics, figures, log = default_paths()
    parser = argparse.ArgumentParser(description="Train Part 3 proxy-risk classifiers.")
    parser.add_argument("--train", type=Path, default=train)
    parser.add_argument("--test", type=Path, default=test)
    parser.add_argument("--manifest", type=Path, default=manifest)
    parser.add_argument("--models-dir", type=Path, default=models)
    parser.add_argument("--metrics-dir", type=Path, default=metrics)
    parser.add_argument("--figures-dir", type=Path, default=figures)
    parser.add_argument("--log-file", type=Path, default=log)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--max-depth", type=int, default=16)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def safe_path(path: Path) -> str:
    try: return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError: return path.name


def configure_logging(path: Path, debug: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    LOGGER.setLevel(level); LOGGER.handlers.clear(); LOGGER.propagate = False
    for handler in (logging.StreamHandler(), logging.FileHandler(path, mode="w", encoding="utf-8")):
        handler.setLevel(level); handler.setFormatter(formatter); LOGGER.addHandler(handler)


def load_inputs(train_path: Path, test_path: Path, manifest_path: Path):
    try:
        train = pd.read_csv(train_path); test = pd.read_csv(test_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, pd.errors.ParserError):
        LOGGER.error("Unable to load classification inputs.", exc_info=True); raise
    predictors = manifest.get("common_predictors", [])
    target = manifest.get("targets", {}).get("classification")
    if not predictors or target != "high_risk":
        raise ValueError("Manifest does not define the expected classification target and predictors.")
    forbidden = {"traffic_volume", "congestion_category", "high_risk", "is_low_visibility", "is_severe_weather"}
    leaked = sorted(forbidden.intersection(predictors))
    if leaked: raise ValueError(f"Classification predictors contain leakage-prone fields: {leaked}")
    required = set(predictors + [target, "date_time"])
    for name, frame in (("train", train), ("test", test)):
        missing = sorted(required.difference(frame.columns))
        if missing: raise ValueError(f"{name} data is missing columns: {missing}")
        if frame[predictors + [target]].isna().any().any(): raise ValueError(f"{name} data contains missing values.")
        values = set(frame[target].unique())
        if not values.issubset({0, 1}): raise ValueError(f"{name} target is not binary: {values}")
    if train[target].nunique() < 2: raise ValueError("Training data must contain both target classes.")
    LOGGER.info("Loaded classification data: train=%d rows, test=%d rows, predictors=%d.", len(train), len(test), len(predictors))
    LOGGER.info("Training class counts: %s.", train[target].value_counts().sort_index().to_dict())
    LOGGER.info("Testing class counts: %s.", test[target].value_counts().sort_index().to_dict())
    return train, test, predictors, target


def build_models(trees: int, max_depth: int):
    if trees <= 0 or max_depth <= 0: raise ValueError("--trees and --max-depth must be greater than zero.")
    return {
        "logistic_regression": Pipeline([
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)),
        ]),
        "random_forest_classifier": RandomForestClassifier(
            n_estimators=trees, max_depth=max_depth, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def evaluate(name, model, x_train, y_train, x_test, y_test):
    LOGGER.info("Training classification model: %s.", name)
    model.fit(x_train, y_train)
    predicted = model.predict(x_test); probability = model.predict_proba(x_test)[:, 1]
    row = {
        "model": name,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
        "precision": float(precision_score(y_test, predicted, zero_division=0)),
        "recall": float(recall_score(y_test, predicted, zero_division=0)),
        "f1": float(f1_score(y_test, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probability)) if y_test.nunique() == 2 else np.nan,
        "pr_auc": float(average_precision_score(y_test, probability)) if y_test.nunique() == 2 else np.nan,
        "train_rows": int(len(x_train)), "test_rows": int(len(x_test)),
    }
    if y_test.nunique() < 2: LOGGER.warning("Test data contains one class; ROC AUC and PR AUC are unavailable.")
    LOGGER.info("%s metrics: accuracy=%.4f, precision=%.4f, recall=%.4f, F1=%.4f, ROC_AUC=%s.", name, row["accuracy"], row["precision"], row["recall"], row["f1"], f'{row["roc_auc"]:.4f}' if np.isfinite(row["roc_auc"]) else "NA")
    return model, predicted, probability, row


def save_roc(predictions: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5)); plotted = False
    for name, subset in predictions.groupby("model", sort=False):
        if subset["actual"].nunique() < 2: continue
        fpr, tpr, _ = roc_curve(subset["actual"], subset["probability"])
        auc = roc_auc_score(subset["actual"], subset["probability"])
        ax.plot(fpr, tpr, label=f"{name.replace('_',' ').title()} (AUC={auc:.3f})"); plotted = True
    ax.plot([0,1],[0,1],"--",label="Chance")
    ax.set(title="Proxy-Risk Classification ROC Curves", xlabel="False positive rate", ylabel="True positive rate")
    if plotted: ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output, dpi=150, bbox_inches="tight"); plt.close(fig)


def save_pr(predictions: pd.DataFrame, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, subset in predictions.groupby("model", sort=False):
        precision, recall, _ = precision_recall_curve(subset["actual"], subset["probability"])
        ap = average_precision_score(subset["actual"], subset["probability"])
        ax.plot(recall, precision, label=f"{name.replace('_',' ').title()} (AP={ap:.3f})")
    ax.set(title="Proxy-Risk Precision-Recall Curves", xlabel="Recall", ylabel="Precision")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(output, dpi=150, bbox_inches="tight"); plt.close(fig)


def save_confusions(predictions: pd.DataFrame, output: Path) -> None:
    models = predictions["model"].unique()
    fig, axes = plt.subplots(1, len(models), figsize=(5.4*len(models), 4.7), squeeze=False)
    for ax, name in zip(axes[0], models):
        subset = predictions.loc[predictions["model"].eq(name)]
        matrix = confusion_matrix(subset["actual"], subset["predicted"], labels=[0,1])
        image = ax.imshow(matrix, cmap="Blues")
        for (i,j), value in np.ndenumerate(matrix): ax.text(j, i, str(value), ha="center", va="center")
        ax.set(title=name.replace("_"," ").title(), xlabel="Predicted", ylabel="Actual", xticks=[0,1], yticks=[0,1])
        fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
    fig.suptitle("Proxy-Risk Confusion Matrices"); fig.tight_layout(); fig.savefig(output, dpi=150, bbox_inches="tight"); plt.close(fig)


def run(args: argparse.Namespace) -> None:
    train, test, predictors, target = load_inputs(args.train, args.test, args.manifest)
    x_train, y_train = train[predictors], train[target].astype(int)
    x_test, y_test = test[predictors], test[target].astype(int)
    args.models_dir.mkdir(parents=True, exist_ok=True); args.metrics_dir.mkdir(parents=True, exist_ok=True); args.figures_dir.mkdir(parents=True, exist_ok=True)
    rows, frames = [], []
    for name, candidate in build_models(args.trees, args.max_depth).items():
        model, pred, prob, row = evaluate(name, candidate, x_train, y_train, x_test, y_test)
        path = args.models_dir / f"{name}.joblib"; joblib.dump(model, path); LOGGER.info("Saved model to %s.", safe_path(path))
        rows.append(row); frames.append(pd.DataFrame({"date_time":test["date_time"],"model":name,"actual":y_test.to_numpy(),"predicted":pred,"probability":prob}))
    metrics = pd.DataFrame(rows).sort_values(["f1","roc_auc"], ascending=False, na_position="last").reset_index(drop=True)
    predictions = pd.concat(frames, ignore_index=True)
    metrics.to_csv(args.metrics_dir/"classification_metrics.csv", index=False)
    predictions.to_csv(args.metrics_dir/"classification_predictions.csv", index=False)
    save_roc(predictions, args.figures_dir/"classification_roc_curve.png")
    save_pr(predictions, args.figures_dir/"classification_precision_recall_curve.png")
    save_confusions(predictions, args.figures_dir/"classification_confusion_matrices.png")
    LOGGER.warning("high_risk is a synthetic proxy and not an observed accident outcome.")
    LOGGER.info("Best classification model by F1: %s.", metrics.iloc[0]["model"])
    LOGGER.info("Saved classification metrics, predictions, and 3 figures.")


def main() -> int:
    args=parse_arguments(); configure_logging(args.log_file,args.debug); LOGGER.info("Starting supervised classification training.")
    try: run(args)
    except (OSError,ValueError,json.JSONDecodeError,pd.errors.ParserError): LOGGER.error("Classification training failed.",exc_info=True); return 1
    LOGGER.info("Supervised classification training completed successfully."); return 0


if __name__ == "__main__": sys.exit(main())
