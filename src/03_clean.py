import hashlib
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("Data/precision_agriculture_dataset.csv")
target = "environmental_condition"

# Add permanent row_id before any other step
df.insert(0, "row_id", range(1, len(df) + 1))

# Irrigation columns directly reflect the target (leakage)
drop_cols = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]

# Audit/context metadata (kept separate, not used as features)
metadata_cols = ["sensor_node_id", "field_zone", "latitude", "longitude"]

predictor_cols = [
    c for c in df.columns
    if c not in drop_cols + metadata_cols + [target, "timestamp", "row_id"]
]

# Check dominant-class accuracy for dropped columns
def dominant_class_acc(col, y):
    ct = pd.crosstab(df[col], y)
    return float(ct.max(axis=1).sum() / ct.values.sum())

evidence = {c: dominant_class_acc(c, df[target]) for c in drop_cols}

dry_agree = int(((df[target] == "Dry_Stress") == (df["soil_moisture_pct"] <= 35)).sum())

ts = pd.to_datetime(df["timestamp"])
diffs = ts.sort_values().diff().dropna()
freq_min = float(diffs.value_counts().idxmax().total_seconds() / 60.0)

n_rows = int(len(df))
missing_count = int(df.isna().sum().sum())
dup_rows = int(df.duplicated().sum())
dup_timestamps = int(df["timestamp"].duplicated().sum())

range_checks = {
    "soil_moisture_pct": (0, 100),
    "relative_humidity_pct": (0, 100),
    "soil_ph": (0, 14),
    "air_temperature_c": (-50, 60),
    "soil_temperature_c": (-50, 60),
    "nitrogen_mg_kg": (0, 1000),
    "phosphorus_mg_kg": (0, 1000),
    "potassium_mg_kg": (0, 1000),
    "battery_level_pct": (0, 100),
}
out_of_range_total = sum(
    int(((df[col] < lo) | (df[col] > hi)).sum())
    for col, (lo, hi) in range_checks.items()
    if col in df.columns
)

# Save cleaned dataset and metadata
clean_cols = ["row_id", "timestamp", target] + predictor_cols
data_clean = df[clean_cols].copy()
data_clean.to_csv("Data/data_clean.csv", index=False)

data_metadata = df[["row_id"] + metadata_cols].copy()
data_metadata.to_csv("Data/data_metadata.csv", index=False)

# Log cleaning decisions
decisions = [
    {
        "rule": "irrigation_status reveals target",
        "column": "irrigation_status",
        "action": "remove from predictors",
        "reason": "Irrigation happens because of Dry_Stress, so it leaks the label.",
        "evidence": f"dominant-class acc = {evidence['irrigation_status']:.4f}; On iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "irrigation_amount_l reveals target",
        "column": "irrigation_amount_l",
        "action": "remove from predictors",
        "reason": "Directly reflects irrigation_status (target leakage).",
        "evidence": f"dominant-class acc = {evidence['irrigation_amount_l']:.4f}; > 0 iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "water_flow_rate_l_min reveals target",
        "column": "water_flow_rate_l_min",
        "action": "remove from predictors",
        "reason": "Directly reflects irrigation_status (target leakage).",
        "evidence": f"dominant-class acc = {evidence['water_flow_rate_l_min']:.4f}; > 0 iff Dry_Stress.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "soil_moisture_pct retained",
        "column": "soil_moisture_pct",
        "action": "keep",
        "reason": "Raw sensor reading behind the Dry_Stress threshold, not a post-label action.",
        "evidence": f"Dry_Stress == (soil_moisture_pct <= 35) for {dry_agree}/{n_rows} rows.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "metadata columns separated",
        "column": "latitude, longitude, sensor_node_id, field_zone",
        "action": "metadata only",
        "reason": "IDs and location/time context, not sensor features.",
        "evidence": f"{len(metadata_cols)} columns + row_id stored in Data/data_metadata.csv; timestamp kept in data_clean.csv.",
        "fixed_or_learned": "fixed",
    },
    {
        "rule": "no rows dropped",
        "column": "all",
        "action": "none",
        "reason": f"Missing={missing_count}, dup_rows={dup_rows}, dup_ts={dup_timestamps}, out_of_range={out_of_range_total}.",
        "evidence": f"Kept all {n_rows} rows.",
        "fixed_or_learned": "fixed",
    },
]
pd.DataFrame(decisions).to_csv("Results/Tables/cleaning_decisions.csv", index=False)

# Save dataset manifest
manifest = {
    "source": "Data/precision_agriculture_dataset.csv",
    "source_version_sha256": hashlib.sha256(open("Data/precision_agriculture_dataset.csv", "rb").read()).hexdigest(),
    "script": "src/03_clean.py",
    "script_version": "1.1",
    "n_rows": n_rows,
    "n_columns_input": int(df.shape[1]),
    "n_columns_clean": len(clean_cols),
    "columns": clean_cols,
    "target": target,
    "row_id": "1..n assigned in original row order",
    "timestamp_frequency_min": freq_min,
    "target_distribution": df[target].value_counts().sort_index().to_dict(),
    "removed_columns": drop_cols,
    "metadata_columns": metadata_cols,
    "predictor_columns": predictor_cols,
    "cleaning_decisions_file": "Results/Tables/cleaning_decisions.csv",
}
with open("Data/dataset_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

# Summary stats for numeric predictors
numeric_cols = [c for c in data_clean.select_dtypes(include=[np.number]).columns if c != "row_id"]
stats = data_clean[numeric_cols].describe().T
stats["skewness"] = data_clean[numeric_cols].skew()
stats["kurtosis"] = data_clean[numeric_cols].kurtosis()
stats["missing_count"] = data_clean[numeric_cols].isna().sum()
stats = stats.reset_index().rename(columns={"index": "column"})
stats.to_csv("Data/Exploratory_Data.csv", index=False)

# Plot class distribution
class_counts = df[target].value_counts().sort_index()
plt.figure(figsize=(8, 5))
plt.bar(class_counts.index, class_counts.values)
plt.title("Class distribution: environmental_condition")
plt.xlabel("Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("Results/Figures/class_distribution.png", dpi=100)
plt.close()

# Write class_distribution.csv
class_dist = pd.DataFrame({
    "class": class_counts.index,
    "count": class_counts.values,
    "percentage": (100 * class_counts.values / n_rows).round(2),
})
class_dist.to_csv("Results/Tables/class_distribution.csv", index=False)

print("Saved data_clean.csv:", data_clean.shape)
print("Saved data_metadata.csv:", data_metadata.shape)
print("Saved cleaning_decisions.csv, dataset_manifest.json, Exploratory_Data.csv, class_distribution.png")
