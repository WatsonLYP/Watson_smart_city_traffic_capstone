"""Train, evaluate, and visualise baseline and ensemble proxy-risk classifiers."""
from __future__ import annotations

import argparse,json,logging,sys
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score,average_precision_score,balanced_accuracy_score,
    confusion_matrix,f1_score,precision_recall_curve,precision_score,recall_score,
    roc_auc_score,roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER=logging.getLogger(__name__); RANDOM_STATE=42
DISCLAIMER="Synthetic proxy outcome, not observed accident data | Evaluation: latest chronological 20% holdout"


def repository_root(): return Path(__file__).resolve().parents[3]
def paths():
    p=repository_root()/"part3_machine_learning"
    return (p/"data/train_data.csv",p/"data/test_data.csv",p/"data/feature_manifest.json",
            p/"models",p/"metrics",p/"figures",p/"logs/classification_training.log")
def arguments():
    vals=paths(); ap=argparse.ArgumentParser(description="Train Part 3 proxy-risk classifiers.")
    for flag,default in zip(("--train","--test","--manifest","--models-dir","--metrics-dir","--figures-dir","--log-file"),vals): ap.add_argument(flag,type=Path,default=default)
    ap.add_argument("--trees",type=int,default=300); ap.add_argument("--max-depth",type=int,default=16); ap.add_argument("--debug",action="store_true")
    return ap.parse_args()
def safe(path):
    try:return path.resolve().relative_to(repository_root().resolve()).as_posix()
    except ValueError:return path.name
def logging_setup(path,debug):
    path.parent.mkdir(parents=True,exist_ok=True); level=logging.DEBUG if debug else logging.INFO
    fmt=logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    LOGGER.setLevel(level);LOGGER.handlers.clear();LOGGER.propagate=False
    for h in (logging.StreamHandler(),logging.FileHandler(path,mode="w",encoding="utf-8")):h.setLevel(level);h.setFormatter(fmt);LOGGER.addHandler(h)
def load(args):
    train=pd.read_csv(args.train);test=pd.read_csv(args.test);manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    f=manifest["common_predictors"];target=manifest["targets"]["classification"]
    leaked=sorted(set(f)&{"traffic_volume","congestion_category","high_risk","is_low_visibility","is_severe_weather"})
    if leaked:raise ValueError(f"Leakage-prone predictors: {leaked}")
    for label,d in (("train",train),("test",test)):
        missing=sorted(set(f+[target,"date_time"])-set(d.columns))
        if missing:raise ValueError(f"{label} missing columns: {missing}")
        if d[f+[target]].isna().any().any():raise ValueError(f"{label} has missing model values")
    LOGGER.info("Loaded classification data: train=%d test=%d predictors=%d.",len(train),len(test),len(f));LOGGER.debug("Predictors: %s",f)
    LOGGER.info("Training class counts: %s.",train[target].value_counts().sort_index().to_dict());LOGGER.info("Testing class counts: %s.",test[target].value_counts().sort_index().to_dict())
    return train,test,f,target
def models(args):
    return {"logistic_regression":Pipeline([("scale",StandardScaler()),("model",LogisticRegression(class_weight="balanced",max_iter=2000,random_state=RANDOM_STATE))]),
            "random_forest_classifier":RandomForestClassifier(n_estimators=args.trees,max_depth=args.max_depth,min_samples_leaf=2,class_weight="balanced",random_state=RANDOM_STATE,n_jobs=-1)}
def fit(args,train,test,f,target):
    rows=[];frames=[]
    for name,m in models(args).items():
        LOGGER.info("Training classification model: %s.",name);m.fit(train[f],train[target].astype(int))
        pred=m.predict(test[f]);prob=m.predict_proba(test[f])[:,1];actual=test[target].astype(int)
        row={"model":name,"accuracy":accuracy_score(actual,pred),"balanced_accuracy":balanced_accuracy_score(actual,pred),"precision":precision_score(actual,pred,zero_division=0),"recall":recall_score(actual,pred,zero_division=0),"f1":f1_score(actual,pred,zero_division=0),"roc_auc":roc_auc_score(actual,prob),"pr_auc":average_precision_score(actual,prob),"train_rows":len(train),"test_rows":len(test)}
        rows.append(row);frames.append(pd.DataFrame({"date_time":test.date_time,"model":name,"actual":actual,"predicted":pred,"probability":prob}));joblib.dump(m,args.models_dir/f"{name}.joblib")
        LOGGER.info("%s accuracy=%.4f precision=%.4f recall=%.4f F1=%.4f ROC_AUC=%.4f.",name,row["accuracy"],row["precision"],row["recall"],row["f1"],row["roc_auc"])
    return pd.DataFrame(rows).sort_values(["f1","roc_auc"],ascending=False),pd.concat(frames,ignore_index=True)
def finish(fig,output,top=.93):
    fig.text(.5,.012,DISCLAIMER,ha="center",fontsize=9);fig.tight_layout(rect=(0,.04,1,top));fig.savefig(output,dpi=150,bbox_inches="tight");plt.close(fig)
def roc_plot(d,output):
    fig,ax=plt.subplots(figsize=(7,5.7))
    for name,s in d.groupby("model",sort=False):
        fpr,tpr,_=roc_curve(s.actual,s.probability);auc=roc_auc_score(s.actual,s.probability);ax.plot(fpr,tpr,label=f"{name.replace('_',' ').title()} (AUC={auc:.3f})")
    ax.plot([0,1],[0,1],"--",label="Chance");ax.set(title="Proxy-Risk Classification ROC Curves",xlabel="False positive rate",ylabel="True positive rate");ax.legend();ax.grid(alpha=.2);finish(fig,output)
def pr_plot(d,output):
    fig,ax=plt.subplots(figsize=(7,5.7));baseline=float(d.drop_duplicates("date_time").actual.mean())
    for name,s in d.groupby("model",sort=False):
        p,r,_=precision_recall_curve(s.actual,s.probability);ap=average_precision_score(s.actual,s.probability);ax.plot(r,p,label=f"{name.replace('_',' ').title()} (AP={ap:.3f})")
    ax.axhline(baseline,linestyle="--",color="gray",label=f"No-skill baseline ({baseline:.3f})");ax.set(title="Proxy-Risk Precision-Recall Curves",xlabel="Recall",ylabel="Precision",xlim=(0,1.02),ylim=(0,1.03));ax.legend();ax.grid(alpha=.2);finish(fig,output)
def confusion_plot(d, output):
    """Plot two matrices with equal panels and a dedicated shared colour bar."""
    names = list(d.model.unique())
    matrices = [
        confusion_matrix(
            d[d.model.eq(name)].actual,
            d[d.model.eq(name)].predicted,
            labels=[0, 1],
        )
        for name in names
    ]
    vmax = max(int(matrix.max()) for matrix in matrices)
    norm = Normalize(0, vmax)

    fig = plt.figure(figsize=(12.8, 6.1))
    grid = fig.add_gridspec(
        nrows=1,
        ncols=3,
        width_ratios=[1, 1, 0.045],
        left=0.08,
        right=0.92,
        bottom=0.27,
        top=0.82,
        wspace=0.42,
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    colourbar_axis = fig.add_subplot(grid[0, 2])
    class_labels = ["Normal", "Proxy\nHigh Risk"]

    image = None
    for axis, name, matrix in zip(axes, names, matrices):
        image = axis.imshow(matrix, cmap="Blues", norm=norm, aspect="equal")
        threshold = vmax * 0.5
        for (row, column), value in np.ndenumerate(matrix):
            axis.text(
                column,
                row,
                f"{value:,}",
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=11,
            )
        axis.set_title(name.replace("_", " ").title(), pad=12)
        axis.set_xlabel("Predicted class", labelpad=10)
        axis.set_ylabel("Actual class")
        axis.set_xticks([0, 1], labels=class_labels)
        axis.set_yticks([0, 1], labels=class_labels)
        axis.tick_params(axis="both", labelsize=10)

    colourbar = fig.colorbar(image, cax=colourbar_axis)
    colourbar.set_label("Observations", labelpad=10)
    fig.suptitle("Proxy-Risk Confusion Matrices", y=0.94)
    fig.text(0.5, 0.035, DISCLAIMER, ha="center", fontsize=9)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)

def run(args):
    train,test,f,target=load(args)
    for x in (args.models_dir,args.metrics_dir,args.figures_dir):x.mkdir(parents=True,exist_ok=True)
    metrics,pred=fit(args,train,test,f,target);metrics.to_csv(args.metrics_dir/"classification_metrics.csv",index=False);pred.to_csv(args.metrics_dir/"classification_predictions.csv",index=False)
    roc_plot(pred,args.figures_dir/"classification_roc_curve.png");pr_plot(pred,args.figures_dir/"classification_precision_recall_curve.png");confusion_plot(pred,args.figures_dir/"classification_confusion_matrices.png")
    LOGGER.warning("high_risk is a synthetic proxy and not an observed accident outcome.");LOGGER.info("Best classification model by F1: %s.",metrics.iloc[0].model);LOGGER.info("Saved classification artifacts and 3 enhanced figures.")
def main():
    args=arguments();logging_setup(args.log_file,args.debug);LOGGER.info("Starting supervised classification training.")
    try:run(args)
    except (OSError,ValueError,KeyError,json.JSONDecodeError,pd.errors.ParserError):LOGGER.error("Classification training failed.",exc_info=True);return 1
    LOGGER.info("Supervised classification training completed successfully.");return 0
if __name__=="__main__":sys.exit(main())
