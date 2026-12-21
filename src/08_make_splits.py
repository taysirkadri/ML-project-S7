"""Workflow Steps 5 to 8: train/dev/test splits and cross-validation splitters.

Reads only Data/data_clean.csv (prints shapes, never rows). Saves to Data/
unless stated otherwise.
"""
import json

import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, TimeSeriesSplit

TARGET = "environmental_condition"
SEED = 42
GAP = 48
TEST_FRAC = 0.15


def iso(ts):
    return pd.Timestamp(ts).isoformat()


# ---------------------------------------------------------------------------
# Step 5: sort by timestamp, test = last 15%, gap = 48 rows before test,
# dev = the rest
# ---------------------------------------------------------------------------
df = pd.read_csv("Data/data_clean.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

n = len(df)
test_size = int(round(TEST_FRAC * n))
test_start = n - test_size
gap_start = test_start - GAP

dev = df.iloc[:gap_start].copy()
gap = df.iloc[gap_start:test_start].copy()
test = df.iloc[test_start:].copy()


def save_index(part_df, partition, path):
    out = part_df[["row_id", "timestamp"]].copy()
    out["partition"] = partition
    out.to_csv(path, index=False)


save_index(dev, "dev", "Data/dev_index.csv")
save_index(gap, "gap", "Data/gap_index.csv")
save_index(test, "test", "Data/test_index.csv")

manifest = json.load(open("Data/dataset_manifest.json"))

summary = {
    "rule": "sort by timestamp; test = last 15% of rows; gap = 48 rows before test; dev = the rest",
    "test_fraction": TEST_FRAC,
    "gap_size": GAP,
    "n_rows": n,
    "date_boundaries": {
        "dev": {"start": iso(dev["timestamp"].min()), "end": iso(dev["timestamp"].max()), "n_rows": int(len(dev))},
        "gap": {"start": iso(gap["timestamp"].min()), "end": iso(gap["timestamp"].max()), "n_rows": int(len(gap))},
        "test": {"start": iso(test["timestamp"].min()), "end": iso(test["timestamp"].max()), "n_rows": int(len(test))},
    },
    "row_counts": {"dev": int(len(dev)), "gap": int(len(gap)), "test": int(len(test))},
    "dataset_sha256": manifest.get("source_version_sha256"),
    "dataset_sha256_source": "Data/dataset_manifest.json (source_version_sha256)",
}
with open("Data/split_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

# ---------------------------------------------------------------------------
# Step 6: RepeatedStratifiedKFold on dev
# ---------------------------------------------------------------------------
dev_sorted = dev.sort_values("timestamp").reset_index(drop=True)
ids = dev_sorted["row_id"].values
y = dev_sorted[TARGET].values
ts_map = dev_sorted.set_index("row_id")["timestamp"]


def write_stratified(n_splits, n_repeats, csv_path, json_path, config_path, class_counts_path):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    splits = list(rskf.split(ids, y))
    rows = []
    json_data = {
        "n_splits": n_splits,
        "n_repeats": n_repeats,
        "random_state": SEED,
        "target": TARGET,
        "method": "RepeatedStratifiedKFold",
        "splits": {},
    }
    class_rows = []
    split_idx = 0
    for repeat_id in range(1, n_repeats + 1):
        json_data["splits"][f"repeat_{repeat_id}"] = {}
        for fold_id in range(1, n_splits + 1):
            train_idx, val_idx = splits[split_idx]
            split_idx += 1
            train_ids = [int(x) for x in ids[train_idx]]
            val_ids = [int(x) for x in ids[val_idx]]
            for r in train_ids:
                rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "row_id": r, "split": "train"})
            for r in val_ids:
                rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "row_id": r, "split": "validation"})
            json_data["splits"][f"repeat_{repeat_id}"][f"fold_{fold_id}"] = {
                "train_row_ids": train_ids,
                "validation_row_ids": val_ids,
            }
            train_part = dev_sorted.iloc[train_idx]
            val_part = dev_sorted.iloc[val_idx]
            for cls, c in train_part[TARGET].value_counts().items():
                class_rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "split": "train",
                                   "class": cls, "count": int(c)})
            for cls, c in val_part[TARGET].value_counts().items():
                class_rows.append({"repeat_id": repeat_id, "fold_id": fold_id, "split": "validation",
                                   "class": cls, "count": int(c)})

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    if json_path:
        with open(json_path, "w") as f:
            json.dump(json_data, f, indent=2)
    if config_path:
        with open(config_path, "w") as f:
            json.dump({
                "n_splits": n_splits, "n_repeats": n_repeats, "random_state": SEED,
                "target": TARGET, "method": "RepeatedStratifiedKFold", "n_dev_rows": int(len(dev_sorted)),
            }, f, indent=2)
    if class_counts_path:
        pd.DataFrame(class_rows).to_csv(class_counts_path, index=False)
    return len(rows)


n_rows_strat = write_stratified(
    10, 3,
    "Data/splits_stratified.csv", "Data/splits_stratified.json",
    "Data/stratified_cv_config.json", "Results/Tables/stratified_class_counts.csv",
)
n_rows_strat_5fold = write_stratified(
    5, 1,
    "Data/splits_stratified_5fold.csv", None, None, None,
)

# ---------------------------------------------------------------------------
# Step 7: TimeSeriesSplit(n_splits=5, gap=48) on dev sorted by timestamp
# ---------------------------------------------------------------------------
tscv = TimeSeriesSplit(n_splits=5, gap=GAP)
ts_rows = []
ts_json = {
    "n_splits": 5, "gap": GAP, "method": "TimeSeriesSplit", "target": TARGET, "folds": {},
}
ts_summary = []
ts_class_rows = []
for fold_id, (train_idx, val_idx) in enumerate(tscv.split(dev_sorted), start=1):
    train_end = int(train_idx[-1])
    val_start = int(val_idx[0])
    gap_idx = list(range(train_end + 1, val_start))
    train_ids = [int(x) for x in ids[train_idx]]
    gap_ids = [int(x) for x in ids[gap_idx]]
    val_ids = [int(x) for x in ids[val_idx]]
    for r in train_ids:
        ts_rows.append({"fold_id": fold_id, "row_id": r, "timestamp": iso(ts_map[r]), "split": "train"})
    for r in gap_ids:
        ts_rows.append({"fold_id": fold_id, "row_id": r, "timestamp": iso(ts_map[r]), "split": "gap"})
    for r in val_ids:
        ts_rows.append({"fold_id": fold_id, "row_id": r, "timestamp": iso(ts_map[r]), "split": "validation"})
    ts_json["folds"][f"fold_{fold_id}"] = {
        "train_row_ids": train_ids,
        "gap_row_ids": gap_ids,
        "validation_row_ids": val_ids,
    }
    train_part = dev_sorted.iloc[train_idx]
    gap_part = dev_sorted.iloc[gap_idx]
    val_part = dev_sorted.iloc[val_idx]
    ts_summary.append({
        "fold_id": fold_id,
        "train_start": iso(train_part["timestamp"].min()),
        "train_end": iso(train_part["timestamp"].max()),
        "gap_start": iso(gap_part["timestamp"].min()),
        "gap_end": iso(gap_part["timestamp"].max()),
        "val_start": iso(val_part["timestamp"].min()),
        "val_end": iso(val_part["timestamp"].max()),
        "n_train": int(len(train_idx)),
        "n_gap": int(len(gap_idx)),
        "n_val": int(len(val_idx)),
    })
    for cls, c in train_part[TARGET].value_counts().items():
        ts_class_rows.append({"fold_id": fold_id, "split": "train", "class": cls, "count": int(c)})
    for cls, c in gap_part[TARGET].value_counts().items():
        ts_class_rows.append({"fold_id": fold_id, "split": "gap", "class": cls, "count": int(c)})
    for cls, c in val_part[TARGET].value_counts().items():
        ts_class_rows.append({"fold_id": fold_id, "split": "validation", "class": cls, "count": int(c)})

pd.DataFrame(ts_rows).to_csv("Data/splits_temporal.csv", index=False)
with open("Data/splits_temporal.json", "w") as f:
    json.dump(ts_json, f, indent=2)
with open("Data/temporal_cv_config.json", "w") as f:
    json.dump({
        "n_splits": 5, "gap": GAP, "method": "TimeSeriesSplit",
        "target": TARGET, "n_dev_rows": int(len(dev_sorted)),
    }, f, indent=2)
pd.DataFrame(ts_summary).to_csv("Results/Tables/temporal_fold_summary.csv", index=False)
pd.DataFrame(ts_class_rows).to_csv("Results/Tables/temporal_class_counts.csv", index=False)

# ---------------------------------------------------------------------------
# Step 8: no spatial splits (see Results/Tables/spatial_group_decision.md)
# ---------------------------------------------------------------------------

# Print only row counts.
print(f"dev={len(dev)} gap={len(gap)} test={len(test)} total={n}")
print(f"splits_stratified.csv rows={n_rows_strat} (10 folds x 3 repeats)")
print(f"splits_stratified_5fold.csv rows={n_rows_strat_5fold} (5 folds x 1 repeat)")
print(f"splits_temporal.csv rows={len(ts_rows)} (5 folds, gap=48)")
