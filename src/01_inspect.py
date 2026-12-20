import pandas as pd
import numpy as np

# Load raw dataset (run from project root)
df = pd.read_csv("Data/precision_agriculture_dataset.csv")
target = "environmental_condition"

n_rows, n_cols = df.shape

# Data types
dtypes = df.dtypes.reset_index().rename(columns={"index": "column", 0: "dtype"})

# Target distribution
class_counts = df[target].value_counts().sort_index()
class_dist = pd.DataFrame({
    "class": class_counts.index,
    "count": class_counts.values,
    "percentage": (100 * class_counts.values / n_rows).round(2),
})

# Missing values (all columns, including those with 0)
missing = df.isna().sum()
missing_report = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (100 * missing.values / n_rows).round(2),
})

# Duplicates
dup_rows = int(df.duplicated().sum())
dup_timestamps = int(df["timestamp"].duplicated().sum())
duplicates_report = pd.DataFrame([{
    "duplicated_rows": dup_rows,
    "duplicated_timestamps": dup_timestamps,
}])

# Basic physical range checks
checks = {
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
invalid_rows = []
for col, (lo, hi) in checks.items():
    if col in df.columns:
        bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        invalid_rows.append({
            "column": col,
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "allowed_min": lo,
            "allowed_max": hi,
            "out_of_range_count": bad,
        })
invalid_df = pd.DataFrame(invalid_rows)

# Timestamp check (expected 30 min step)
ts = pd.to_datetime(df["timestamp"])
ts_sorted = ts.sort_values().reset_index(drop=True)
diffs = ts_sorted.diff().dropna()
gaps = diffs[diffs != pd.Timedelta(minutes=30)]
timestamp_checks = pd.DataFrame([{
    "timestamp_parsed_ok": bool(ts.notna().all()),
    "chronological_in_original_order": bool((ts == ts_sorted).all()),
    "min_gap_minutes": float(diffs.min().total_seconds() / 60.0),
    "max_gap_minutes": float(diffs.max().total_seconds() / 60.0),
    "gaps_not_30min": int(len(gaps)),
    "duplicate_timestamps": dup_timestamps,
    "time_range_start": str(ts.min()),
    "time_range_end": str(ts.max()),
}])

n_sensors = int(df["sensor_node_id"].nunique()) if "sensor_node_id" in df.columns else None
n_zones = int(df["field_zone"].nunique()) if "field_zone" in df.columns else None

# Build flat quality report (check, item, value, details)
report_rows = []

# Shape
report_rows.append({"check": "shape", "item": "rows", "value": n_rows, "details": ""})
report_rows.append({"check": "shape", "item": "columns", "value": n_cols, "details": ""})

# Target
report_rows.append({"check": "target", "item": "column", "value": target, "details": ""})
report_rows.append({"check": "target", "item": "n_sensors", "value": n_sensors, "details": ""})
report_rows.append({"check": "target", "item": "n_zones", "value": n_zones, "details": ""})

# Dtypes
for _, row in dtypes.iterrows():
    report_rows.append({"check": "dtypes", "item": row["column"], "value": str(row["dtype"]), "details": ""})

# Target distribution
for _, row in class_dist.iterrows():
    report_rows.append({"check": "target_distribution", "item": row["class"], "value": row["count"], "details": f"{row['percentage']:.2f}%"})

for _, row in missing_report.iterrows():
    report_rows.append({"check": "missing_values", "item": row["column"], "value": row["missing_count"], "details": f"{row['missing_percentage']:.2f}%"})

# Duplicates
report_rows.append({"check": "duplicates", "item": "duplicated_rows", "value": dup_rows, "details": ""})
report_rows.append({"check": "duplicates", "item": "duplicated_timestamps", "value": dup_timestamps, "details": ""})

# Invalid values
for _, row in invalid_df.iterrows():
    report_rows.append({
        "check": "invalid_values",
        "item": row["column"],
        "value": row["out_of_range_count"],
        "details": f"range [{row['allowed_min']}, {row['allowed_max']}], observed [{row['min']}, {row['max']}]",
    })

# Timestamp checks
for col in timestamp_checks.columns:
    val = timestamp_checks[col].iloc[0]
    report_rows.append({"check": "timestamp_checks", "item": col, "value": val, "details": ""})

quality_report = pd.DataFrame(report_rows, columns=["check", "item", "value", "details"])
report_path = "Results/Tables/data_quality_report.csv"
quality_report.to_csv(report_path, index=False)

print("Done:", n_rows, "rows,", n_cols, "cols | saved to", report_path)
print("Duplicate rows:", dup_rows, "| Duplicate timestamps:", dup_timestamps)
