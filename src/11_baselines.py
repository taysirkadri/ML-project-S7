"""Phase 4, Step 12: Baseline models (B1-B4) with E1 preprocessing across the
four validation strategies. Copies data loading, build_folds(), leakage asserts
and make_pipeline preprocessing from 10_cross_validation.py.
"""
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, precision_recall_fscore_support)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "environmental_condition"
SEED = 42
MODEL_NAME = "baseline"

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


# ---------------- E1 preprocessing (median imputer, one-hot, StandardScaler) ----------------
def make_pipeline(model):
    num_steps = [("impute", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler())]
    cat_steps = [("impute", SimpleImputer(strategy="most_frequent")),
                 ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]
    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), NUM),
        ("cat", Pipeline(cat_steps), CAT),
    ])
    return Pipeline([("pre", pre), ("model", model)])


BASELINES = {
    "B1_Dummy_most_frequent": DummyClassifier(strategy="most_frequent"),
    "B2_Dummy_stratified": DummyClassifier(strategy="stratified", random_state=SEED),
    "B3_GaussianNB": GaussianNB(),
    "B4_DecisionTree": DecisionTreeClassifier(random_state=SEED),
}

# ---------------- folds ----------------
def build_folds():
    folds = []
    s = pd.read_csv("Data/splits_stratified_5fold.csv")
    for f, g in s.groupby("fold_id"):
        folds.append(("stratified_kfold", 1, f, g.loc[g["split"] == "train", "row_id"].values,
                      g.loc[g["split"] == "validation", "row_id"].values))
    t = pd.read_csv("Data/splits_temporal.csv")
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

# ---------------- run ----------------
metric_rows = []
for bname, model in BASELINES.items():
    for strategy, repeat_id, f, tr, va in FOLDS:
        pipe = make_pipeline(model)
        X_tr, y_tr = dev.loc[tr], dev.loc[tr, TARGET]
        X_va, y_va = dev.loc[va], dev.loc[va, TARGET]

        t0 = time.perf_counter()
        pipe.fit(X_tr, y_tr)
        train_time = time.perf_counter() - t0
        t0 = time.perf_counter()
        y_pred = pipe.predict(X_va)
        infer_time = time.perf_counter() - t0

        p, r, f1, _ = precision_recall_fscore_support(y_va, y_pred, labels=CLASSES, zero_division=0)
        row = {
            "validation_strategy": strategy, "repeat_id": repeat_id, "fold_id": f,
            "model_name": bname, "preprocessing_config": "E1",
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
        metric_rows.append(row)
    print(f"done {bname}")

fold_metrics = pd.DataFrame(metric_rows)
fold_metrics.to_csv("Results/Tables/baseline_fold_metrics.csv", index=False)

METRICS = ["macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"]
agg = fold_metrics.groupby(["validation_strategy", "model_name"], sort=False)[METRICS].mean().reset_index()

lr = pd.read_csv("Results/Tables/compare_cv_results.csv")
lr = lr[lr["preprocessing_config"] == "E1_C1_basic"][
    ["validation_strategy", "macro_f1_mean", "balanced_accuracy_mean", "accuracy_mean", "weighted_f1_mean"]]
lr = lr.rename(columns={"macro_f1_mean": "lr_macro_f1", "balanced_accuracy_mean": "lr_balanced_accuracy",
                        "accuracy_mean": "lr_accuracy", "weighted_f1_mean": "lr_weighted_f1"})

rows = []
for _, r in agg.iterrows():
    l = lr[lr["validation_strategy"] == r["validation_strategy"]].iloc[0]
    rows.append({
        "baseline": r["model_name"],
        "validation_strategy": r["validation_strategy"],
        "macro_f1": r["macro_f1"], "balanced_accuracy": r["balanced_accuracy"],
        "accuracy": r["accuracy"], "weighted_f1": r["weighted_f1"],
        "lr_macro_f1": l["lr_macro_f1"], "lr_balanced_accuracy": l["lr_balanced_accuracy"],
        "lr_accuracy": l["lr_accuracy"], "lr_weighted_f1": l["lr_weighted_f1"],
        "delta_macro_f1": r["macro_f1"] - l["lr_macro_f1"],
        "delta_balanced_accuracy": r["balanced_accuracy"] - l["lr_balanced_accuracy"],
        "delta_accuracy": r["accuracy"] - l["lr_accuracy"],
        "delta_weighted_f1": r["weighted_f1"] - l["lr_weighted_f1"],
    })
out = pd.DataFrame(rows)
out.to_csv("Results/Tables/baseline_vs_lr.csv", index=False)

print(out[["baseline", "validation_strategy", "macro_f1", "balanced_accuracy", "accuracy", "weighted_f1",
           "lr_macro_f1", "delta_macro_f1"]].to_string(index=False))
