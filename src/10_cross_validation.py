"""Phase 4, Steps 9 and 11: Logistic Regression compared across preprocessing
configurations and four validation strategies. Every data-dependent step
(imputer, clipping thresholds, scaler, encoder) is inside a Pipeline that is
fitted on the training rows of each fold only. The test set is never loaded.
"""
import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

TARGET = "environmental_condition"
SEED = 42
MODEL_NAME = "LogisticRegression"
MODEL_PARAMS = {"max_iter": 2000, "random_state": SEED}  # other parameters: sklearn defaults
# Non-convergence (expected without scaling) is recorded in the "converged" column instead
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# ---------------- data (development rows only) ----------------
clean = pd.read_csv("Data/data_clean.csv")
meta = pd.read_csv("Data/data_metadata.csv")[["row_id", "sensor_node_id", "field_zone"]]
tfeat = pd.read_csv("Data/temporal_features.csv")
data = clean.merge(meta, on="row_id").merge(tfeat, on="row_id")
data["timestamp"] = pd.to_datetime(data["timestamp"])

dev_ids = set(pd.read_csv("Data/dev_index.csv")["row_id"])
test_ids = set(pd.read_csv("Data/test_index.csv")["row_id"])
dev = data[data["row_id"].isin(dev_ids)].set_index("row_id").sort_index()

CAT = ["crop_type", "growth_stage", "sensor_status"]
NUM = [c for c in clean.columns if c not in CAT + ["row_id", "timestamp", TARGET]]
TEMPORAL = [c for c in tfeat.columns if c != "row_id"]
CLASSES = sorted(dev[TARGET].unique())


# ---------------- Step 9: preprocessing fitted inside each fold ----------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to quantiles learned on the training fold."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def make_pipeline(scaler="standard", winsorize=False, temporal=False):
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if winsorize:
        num_steps.append(("clip", Winsorizer()))
    if scaler == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scaler == "robust":
        num_steps.append(("scale", RobustScaler()))
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), NUM + (TEMPORAL if temporal else [])),
        ("cat", Pipeline(cat_steps), CAT),
    ])
    return Pipeline([("pre", pre), ("model", LogisticRegression(**MODEL_PARAMS))])


# One component changed at a time against C1 (E2 skipped, see experiment_config.json)
EXPERIMENTS = {
    "E1_C1_basic": dict(scaler="standard"),
    "E3_C3_no_scaling": dict(scaler=None),
    "E3_C3_robust_scaler": dict(scaler="robust"),
    "E4_C4_winsorize_1_99": dict(scaler="standard", winsorize=True),
    "E5_C5_temporal_features": dict(scaler="standard", temporal=True),
}


# ---------------- folds: the same indices for every configuration ----------------
def build_folds():
    folds = []
    s = pd.read_csv("Data/splits_stratified_5fold.csv")
    for f, g in s.groupby("fold_id"):
        folds.append(("stratified_kfold", 1, f, g.loc[g["split"] == "train", "row_id"].values,
                      g.loc[g["split"] == "validation", "row_id"].values))
    t = pd.read_csv("Data/splits_temporal.csv")  # gap rows are excluded from both sides
    for f, g in t.groupby("fold_id"):
        folds.append(("time_series_split", None, f, g.loc[g["split"] == "train", "row_id"].values,
                      g.loc[g["split"] == "validation", "row_id"].values))
    sp = pd.read_csv("Data/splits_spatial.csv")
    for col, name in [("sensor_node_id", "group_kfold_sensor"), ("field_zone", "group_kfold_zone")]:
        for f, g in sp[sp["grouping"] == col].groupby("fold_id"):
            folds.append((name, None, f, g.loc[g["split"] == "train", "row_id"].values,
                          g.loc[g["split"] == "validation", "row_id"].values))
    return folds


FOLDS = build_folds()

# Mandatory leakage checks on every fold
for strategy, _, f, tr, va in FOLDS:
    assert not set(tr) & set(va), f"{strategy} fold {f}: train/validation overlap"
    assert not (set(tr) | set(va)) & test_ids, f"{strategy} fold {f}: test row in fold"
    if strategy == "time_series_split":
        assert dev.loc[tr, "timestamp"].max() < dev.loc[va, "timestamp"].min()
    if strategy.startswith("group_kfold"):
        col = "sensor_node_id" if strategy.endswith("sensor") else "field_zone"
        assert not set(dev.loc[tr, col]) & set(dev.loc[va, col]), f"{strategy} fold {f}: group leak"
print(f"{len(FOLDS)} folds passed leakage checks")

# ---------------- Step 11: run ----------------
metric_rows, pred_frames = [], []
for config, kwargs in EXPERIMENTS.items():
    for strategy, repeat_id, f, tr, va in FOLDS:
        pipe = make_pipeline(**kwargs)
        X_tr, y_tr = dev.loc[tr], dev.loc[tr, TARGET]
        X_va, y_va = dev.loc[va], dev.loc[va, TARGET]

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        proba = pipe.predict_proba(X_va)
        y_pred = pipe.classes_[proba.argmax(axis=1)]
        infer_time = time.perf_counter() - t0

        p, r, f1, _ = precision_recall_fscore_support(y_va, y_pred, labels=CLASSES, zero_division=0)
        row = {
            "validation_strategy": strategy, "repeat_id": repeat_id, "fold_id": f,
            "model_name": MODEL_NAME, "preprocessing_config": config,
            "n_train": len(tr), "n_validation": len(va),
            "accuracy": accuracy_score(y_va, y_pred),
            "macro_f1": f1_score(y_va, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_va, y_pred, average="weighted", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_va, y_pred),
        }
        for i, c in enumerate(CLASSES):
            row[f"precision_{c}"], row[f"recall_{c}"], row[f"f1_{c}"] = p[i], r[i], f1[i]
        row["train_time_s"] = round(train_time, 4)
        row["inference_time_s"] = round(infer_time, 4)
        row["converged"] = bool(pipe.named_steps["model"].n_iter_.max() < MODEL_PARAMS["max_iter"])
        metric_rows.append(row)

        pf = pd.DataFrame({"row_id": va, "y_true": y_va.values, "y_pred": y_pred})
        for i, c in enumerate(pipe.classes_):
            pf[f"proba_{c}"] = proba[:, i].round(4)
        pf["validation_strategy"], pf["repeat_id"], pf["fold_id"] = strategy, repeat_id, f
        pf["model_name"], pf["preprocessing_config"] = MODEL_NAME, config
        pred_frames.append(pf)
    print(f"done {config}")

fold_metrics = pd.DataFrame(metric_rows)
fold_metrics.to_csv("Results/Tables/fold_metrics.csv", index=False)
predictions = pd.concat(pred_frames, ignore_index=True)
predictions.to_csv("Results/Tables/fold_predictions.csv", index=False)

METRICS = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]
agg = fold_metrics.groupby(["validation_strategy", "model_name", "preprocessing_config"], sort=False)
compare = agg[METRICS].agg(["mean", "std"])
compare.columns = [f"{m}_{s}" for m, s in compare.columns]
compare["n_folds"] = agg.size()
compare["train_time_s_mean"] = agg["train_time_s"].mean()
compare["all_folds_converged"] = agg["converged"].all()
compare = compare.reset_index().round(4)
compare.to_csv("Results/Tables/compare_cv_results.csv", index=False)

# ---------------- experiment / model configuration ----------------
with open("Data/experiment_config.json", "w") as fh:
    json.dump({
        "model_name": MODEL_NAME,
        "model": "sklearn.linear_model.LogisticRegression",
        "model_params": MODEL_PARAMS,
        "target": TARGET,
        "numeric_features": NUM,
        "categorical_features": CAT,
        "temporal_features": TEMPORAL,
        "experiments": {k: {"scaler": v.get("scaler"), "winsorize_1_99": v.get("winsorize", False),
                            "temporal_features": v.get("temporal", False)} for k, v in EXPERIMENTS.items()},
        "C1_reference": "median imputer + one-hot (handle_unknown=ignore) + StandardScaler on numeric",
        "E2_skipped": "C2 imputation not run: data_clean.csv has 0 missing values "
                      "(Results/Tables/data_quality_report.csv), so median/mean/KNN imputation give identical inputs",
        "validation_strategies": {
            "stratified_kfold": "Data/splits_stratified_5fold.csv (5 folds, seed 42)",
            "time_series_split": "Data/splits_temporal.csv (5 folds, gap 48 rows excluded)",
            "group_kfold_sensor": "Data/splits_spatial.csv, grouping=sensor_node_id (GroupKFold, 5 folds)",
            "group_kfold_zone": "Data/splits_spatial.csv, grouping=field_zone (GroupKFold, 5 folds, 1 zone per fold)",
        },
        "spatial_warning": "sensor_node_id and field_zone are not stable physical locations "
                           "(Results/Tables/spatial_group_decision.md); group results measure unseen "
                           "sensor IDs / zone labels, not unseen places",
        "fit_rule": "every transformer is fitted on the training rows of each fold only; test set never loaded",
    }, fh, indent=2)

# ---------------- figures ----------------
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
STRATS = list(dict.fromkeys(fold_metrics["validation_strategy"]))
LABELS = {"stratified_kfold": "Stratified K-Fold", "time_series_split": "TimeSeriesSplit",
          "group_kfold_sensor": "GroupKFold by sensor ID*", "group_kfold_zone": "GroupKFold by zone*"}
configs = list(EXPERIMENTS)

fig, axes = plt.subplots(2, 4, figsize=(17, 7), sharex=True, sharey=True)
for row, metric in enumerate(["macro_f1", "balanced_accuracy"]):
    for col, s in enumerate(STRATS):
        ax = axes[row, col]
        d = compare[compare["validation_strategy"] == s].set_index("preprocessing_config").loc[configs]
        y = np.arange(len(configs))[::-1]
        ax.barh(y, d[f"{metric}_mean"], height=0.55, color=BLUE, xerr=d[f"{metric}_std"],
                error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
        for yi, v, sd in zip(y, d[f"{metric}_mean"], d[f"{metric}_std"]):
            ax.text(min(v + sd + 0.02, 0.9), yi, f"{v:.3f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(y)
        ax.set_yticklabels(configs, fontsize=8, color=INK)
        ax.set_xlim(0, 1)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if row == 0:
            ax.set_title(LABELS[s], fontsize=10, color=INK)
        if col == 0:
            ax.set_ylabel(metric.replace("_", " "), fontsize=10, color=INK)
fig.suptitle("Logistic Regression: mean ± std over 5 folds, per validation strategy", color=INK)
fig.text(0.01, 0.005, "* sensor IDs and zones are not fixed physical locations: these measure unseen "
         "sensor IDs / zone labels, not unseen places.", fontsize=8, color=INK2)
plt.tight_layout(rect=(0, 0.02, 1, 1))
plt.savefig("Results/Figures/cv_results_comparison.png", dpi=120)
plt.close()

# Confusion matrix of the best configuration (highest mean macro-F1) per strategy
cmap = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
fig, axes = plt.subplots(2, 2, figsize=(13, 12))
for ax, s in zip(axes.ravel(), STRATS):
    best = compare[compare["validation_strategy"] == s].sort_values("macro_f1_mean").iloc[-1]["preprocessing_config"]
    d = predictions[(predictions["validation_strategy"] == s) & (predictions["preprocessing_config"] == best)]
    cm = confusion_matrix(d["y_true"], d["y_pred"], labels=CLASSES)
    pct = cm / cm.sum(axis=1, keepdims=True)
    ax.imshow(pct, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{pct[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if pct[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(CLASSES, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{LABELS[s]}\n{best}", fontsize=9, color=INK)
fig.suptitle("Logistic Regression: confusion matrices summed over validation folds (row %, count)", color=INK)
plt.tight_layout(rect=(0, 0, 1, 0.92))
plt.savefig("Results/Figures/confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close()

print(compare[["validation_strategy", "preprocessing_config", "macro_f1_mean", "macro_f1_std",
               "balanced_accuracy_mean", "accuracy_mean", "all_folds_converged"]].to_string(index=False))
