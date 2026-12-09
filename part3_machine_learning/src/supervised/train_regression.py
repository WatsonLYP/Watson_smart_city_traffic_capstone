"""Train, evaluate, and visualise baseline and ensemble traffic regressors."""
from __future__ import annotations

import argparse, json, logging, sys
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
RANDOM_STATE = 42
TEST_CAPTION = "Evaluation: latest chronological 20% holdout"


def repository_root() -> Path:
    return Path(__file__).resolve().parents[3]


def paths():
    p = repository_root() / "part3_machine_learning"
    return (p/"data/train_data.csv", p/"data/test_data.csv", p/"data/feature_manifest.json",
            p/"models", p/"metrics", p/"figures", p/"logs/regression_training.log")


def arguments():
    train, test, manifest, models, metrics, figures, log = paths()
    ap = argparse.ArgumentParser(description="Train Part 3 traffic-volume regression models.")
    for flag, default in [("--train",train),("--test",test),("--manifest",manifest),
                          ("--models-dir",models),("--metrics-dir",metrics),
                          ("--figures-dir",figures),("--log-file",log)]:
        ap.add_argument(flag, type=Path, default=default)
    ap.add_argument("--trees", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=18)
    ap.add_argument("--debug", action="store_true")
    return ap.parse_args()


def safe(path: Path) -> str:
    try: return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError: return path.name


def logging_setup(path: Path, debug: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if debug else logging.INFO
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    LOGGER.setLevel(level); LOGGER.handlers.clear(); LOGGER.propagate = False
    for h in (logging.StreamHandler(), logging.FileHandler(path, mode="w", encoding="utf-8")):
        h.setLevel(level); h.setFormatter(fmt); LOGGER.addHandler(h)


def load(args):
    train = pd.read_csv(args.train); test = pd.read_csv(args.test)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    features = manifest["common_predictors"]; target = manifest["targets"]["regression"]
    required = set(features + [target, "date_time"])
    for label, frame in (("train",train),("test",test)):
        missing = sorted(required - set(frame.columns))
        if missing: raise ValueError(f"{label} data missing columns: {missing}")
        if frame[features+[target]].isna().any().any(): raise ValueError(f"{label} data has missing model values")
    LOGGER.info("Loaded regression data: train=%d, test=%d, predictors=%d.", len(train),len(test),len(features))
    LOGGER.debug("Predictors: %s", features)
    return train, test, features, target


def model_set(args):
    if args.trees <= 0 or args.max_depth <= 0: raise ValueError("trees and max-depth must be positive")
    return {
        "linear_regression": Pipeline([("scale",StandardScaler()),("model",LinearRegression())]),
        "random_forest_regressor": RandomForestRegressor(
            n_estimators=args.trees,max_depth=args.max_depth,min_samples_leaf=2,
            random_state=RANDOM_STATE,n_jobs=-1),
    }


def fit_models(args, train, test, features, target):
    rows=[]; frames=[]
    for name, model in model_set(args).items():
        LOGGER.info("Training regression model: %s.", name)
        model.fit(train[features],train[target]); pred=model.predict(test[features])
        row={"model":name,"mae":mean_absolute_error(test[target],pred),
             "rmse":np.sqrt(mean_squared_error(test[target],pred)),
             "r2":r2_score(test[target],pred),"train_rows":len(train),"test_rows":len(test)}
        rows.append(row)
        frames.append(pd.DataFrame({"date_time":test.date_time,"model":name,"actual":test[target],
                                    "predicted":pred,"residual":test[target].to_numpy()-pred}))
        joblib.dump(model,args.models_dir/f"{name}.joblib")
        LOGGER.info("%s: MAE=%.2f RMSE=%.2f R2=%.4f.",name,row["mae"],row["rmse"],row["r2"])
    return pd.DataFrame(rows).sort_values("mae"), pd.concat(frames,ignore_index=True)


def metric_map(metrics):
    return metrics.set_index("model").to_dict("index")


def actual_plot(predictions, metrics, output):
    names=list(predictions.model.unique()); values=metric_map(metrics)
    low=float(min(predictions.actual.min(),predictions.predicted.min())); high=float(max(predictions.actual.max(),predictions.predicted.max()))
    pad=(high-low)*.04; limits=(low-pad,high+pad)
    fig,axes=plt.subplots(1,len(names),figsize=(6.5*len(names),5.5),sharex=True,sharey=True,squeeze=False)
    for ax,name in zip(axes[0],names):
        d=predictions[predictions.model.eq(name)]; m=values[name]
        ax.scatter(d.actual,d.predicted,s=9,alpha=.27)
        ax.plot(limits,limits,"--",linewidth=1.5)
        ax.set_xlim(limits); ax.set_ylim(limits); ax.set_aspect("equal",adjustable="box")
        ax.set_title(f"{name.replace('_',' ').title()}\nMAE={m['mae']:.1f} | R²={m['r2']:.3f}")
        ax.set_xlabel("Actual traffic volume"); ax.set_ylabel("Predicted traffic volume"); ax.grid(alpha=.2)
    fig.suptitle("Regression: Actual versus Predicted Traffic Volume",y=.98)
    fig.text(.5,.015,TEST_CAPTION,ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95)); fig.savefig(output,dpi=150,bbox_inches="tight"); plt.close(fig)


def residual_plot(predictions, metrics, output):
    names=list(predictions.model.unique()); values=metric_map(metrics)
    max_abs=float(np.abs(predictions.residual).max())*1.04
    fig,axes=plt.subplots(1,len(names),figsize=(6.5*len(names),5.5),sharey=True,squeeze=False)
    for ax,name in zip(axes[0],names):
        d=predictions[predictions.model.eq(name)]; m=values[name]
        ax.scatter(d.predicted,d.residual,s=9,alpha=.27); ax.axhline(0,linestyle="--",linewidth=1.5)
        ax.set_ylim(-max_abs,max_abs)
        ax.set_title(f"{name.replace('_',' ').title()}\nRMSE={m['rmse']:.1f} | R²={m['r2']:.3f}")
        ax.set_xlabel("Predicted traffic volume"); ax.set_ylabel("Residual (actual - predicted)"); ax.grid(alpha=.2)
    fig.suptitle("Regression Residual Diagnostics",y=.98)
    fig.text(.5,.015,TEST_CAPTION,ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95)); fig.savefig(output,dpi=150,bbox_inches="tight"); plt.close(fig)


def residual_distribution(predictions, metrics, output):
    names=list(predictions.model.unique()); values=metric_map(metrics)
    low=float(predictions.residual.quantile(.005)); high=float(predictions.residual.quantile(.995))
    bins=np.linspace(low,high,70)
    fig,axes=plt.subplots(1,len(names),figsize=(6.5*len(names),4.8),sharex=True,sharey=True,squeeze=False)
    for ax,name in zip(axes[0],names):
        d=predictions[predictions.model.eq(name)]; m=values[name]
        ax.hist(d.residual,bins=bins,alpha=.78,edgecolor="white"); ax.axvline(0,linestyle="--",linewidth=1.5)
        ax.set_title(f"{name.replace('_',' ').title()}\nMAE={m['mae']:.1f} | RMSE={m['rmse']:.1f}")
        ax.set_xlabel("Residual (actual - predicted)"); ax.set_ylabel("Observations"); ax.grid(axis="y",alpha=.2)
    fig.suptitle("Regression Residual Distributions (0.5th–99.5th Percentiles)",y=.98)
    fig.text(.5,.015,TEST_CAPTION,ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.035,1,.95)); fig.savefig(output,dpi=150,bbox_inches="tight"); plt.close(fig)


def run(args):
    train,test,features,target=load(args)
    for d in (args.models_dir,args.metrics_dir,args.figures_dir): d.mkdir(parents=True,exist_ok=True)
    metrics,predictions=fit_models(args,train,test,features,target)
    metrics.to_csv(args.metrics_dir/"regression_metrics.csv",index=False)
    predictions.to_csv(args.metrics_dir/"regression_predictions.csv",index=False)
    actual_plot(predictions,metrics,args.figures_dir/"regression_actual_vs_predicted.png")
    residual_plot(predictions,metrics,args.figures_dir/"regression_residuals.png")
    residual_distribution(predictions,metrics,args.figures_dir/"regression_residual_distribution.png")
    LOGGER.info("Best regression model by MAE: %s.",metrics.iloc[0].model)
    LOGGER.info("Saved regression artifacts and 3 enhanced figures.")


def main():
    args=arguments(); logging_setup(args.log_file,args.debug); LOGGER.info("Starting supervised regression training.")
    try: run(args)
    except (OSError,ValueError,KeyError,json.JSONDecodeError,pd.errors.ParserError): LOGGER.error("Regression training failed.",exc_info=True); return 1
    LOGGER.info("Supervised regression training completed successfully."); return 0

if __name__=="__main__": sys.exit(main())
