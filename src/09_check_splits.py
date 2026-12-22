"""Step 9: mandatory leakage checks on the saved split files only."""
import pandas as pd

dev = pd.read_csv("Data/dev_index.csv")
gap = pd.read_csv("Data/gap_index.csv")
test = pd.read_csv("Data/test_index.csv")
strat = pd.read_csv("Data/splits_stratified.csv")
temp = pd.read_csv("Data/splits_temporal.csv")
class_counts = pd.read_csv("Results/Tables/stratified_class_counts.csv")

results = []


def add(name, ok, detail=""):
    results.append({"check": name, "status": "PASS" if ok else "FAIL", "detail": detail})
    print(f"{name}: {'PASS' if ok else 'FAIL'} {detail}".strip())


# 1. row_id unique across dev/gap/test index files
all_index = pd.concat([dev[["row_id"]], gap[["row_id"]], test[["row_id"]]])
add("row_id_unique", all_index["row_id"].is_unique,
    f"unique={all_index['row_id'].nunique()} total={len(all_index)}")

# 2. no train/validation overlap in any fold (stratified)
overlap_ok = True
for (r, f), g in strat.groupby(["repeat_id", "fold_id"]):
    train = set(g.loc[g["split"] == "train", "row_id"])
    val = set(g.loc[g["split"] == "validation", "row_id"])
    if train & val:
        overlap_ok = False
add("no_train_val_overlap_per_fold", overlap_ok)

# 3. each dev row validated exactly once per repeat (stratified)
val_only = strat[strat["split"] == "validation"]
per_repeat = val_only.groupby("repeat_id")["row_id"].nunique()
val_once = (val_only.groupby(["repeat_id", "row_id"]).size() == 1).all()
all_covered = (per_repeat == len(dev)).all()
add("each_dev_row_validated_once_per_repeat", val_once and all_covered,
    f"per_repeat_nunique={per_repeat.to_dict()}")

# 4. no test row_id in dev or gap
dev_gap_ids = set(dev["row_id"]) | set(gap["row_id"])
test_ids = set(test["row_id"])
add("no_test_row_id_in_dev_or_gap", len(test_ids & dev_gap_ids) == 0,
    f"overlap={len(test_ids & dev_gap_ids)}")

# 5. every temporal train timestamp precedes its validation timestamps by >= 48 rows
temporal_ok = True
details = []
for f, g in temp.groupby("fold_id"):
    train_max = g.loc[g["split"] == "train", "timestamp"].max()
    val_min = g.loc[g["split"] == "validation", "timestamp"].min()
    n_gap = int((g["split"] == "gap").sum())
    if not (train_max < val_min and n_gap >= 48):
        temporal_ok = False
    details.append(f"fold{f}: train_max<val_min={bool(train_max < val_min)} gap={n_gap}")
add("temporal_train_precedes_val_by_48_rows", temporal_ok, "; ".join(details))

# 6. stratified class proportions within 0.01 of dev proportions
# dev proportions from repeat 1 fold 1 (train + validation == all dev rows, disjoint)
base = class_counts[(class_counts["repeat_id"] == 1) & (class_counts["fold_id"] == 1)]
dev_counts = base.groupby("class")["count"].sum()
dev_prop = dev_counts / dev_counts.sum()

prop_ok = True
prop_details = []
for (r, f), g in class_counts.groupby(["repeat_id", "fold_id"]):
    for split in ("train", "validation"):
        sub = g[g["split"] == split]
        counts = sub.groupby("class")["count"].sum()
        prop = counts / counts.sum()
        for c in dev_prop.index.union(prop.index):
            if abs(prop.get(c, 0.0) - dev_prop.get(c, 0.0)) > 0.01:
                prop_ok = False
                prop_details.append(f"r{r}f{f} {split} class {c}: dev={dev_prop.get(c, 0):.4f} split={prop.get(c, 0):.4f}")
add("stratified_class_props_within_0.01_of_dev", prop_ok,
    "; ".join(prop_details) if prop_details else "all within 0.01")

# 7. spatial group isolation: no validation group appears in training in the same fold
spatial = pd.read_csv("Data/splits_spatial.csv")
iso_ok = True
iso_details = []
for (grouping, f), g in spatial.groupby(["grouping", "fold_id"]):
    shared = set(g.loc[g["split"] == "train", "group_id"]) & set(g.loc[g["split"] == "validation", "group_id"])
    if shared or set(g["row_id"]) & test_ids:
        iso_ok = False
    iso_details.append(f"{grouping} fold{f}: shared_groups={len(shared)}")
add("spatial_group_isolation", iso_ok, "; ".join(iso_details))

pd.DataFrame(results).to_csv("Results/Tables/split_checks.csv", index=False)
print(f"\nSaved Results/Tables/split_checks.csv ({len(results)} checks)")
