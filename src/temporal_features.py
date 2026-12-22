"""Phase 4, Step 10: temporal features built only from earlier observations."""
import json
import numpy as np
import pandas as pd

df = pd.read_csv("Data/data_clean.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)
dev_ids = set(pd.read_csv("Data/dev_index.csv")["row_id"])

# Lag only variables with real memory (lag-1 autocorrelation > 0.1),
# measured on DEVELOPMENT rows only so the test set does not influence the choice.
numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != "row_id"]
dev = df[df["row_id"].isin(dev_ids)]
autocorr = {c: round(float(dev[c].autocorr(1)), 3) for c in numeric}
lag_vars = [c for c in numeric if autocorr[c] > 0.1]

feat = pd.DataFrame({"row_id": df["row_id"]})
hour = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60
feat["hour_sin"] = np.sin(2 * np.pi * hour / 24)
feat["hour_cos"] = np.cos(2 * np.pi * hour / 24)
for c in lag_vars:
    feat[f"{c}_lag_1"] = df[c].shift(1)
    feat[f"{c}_lag_2"] = df[c].shift(2)
    feat[f"{c}_roll_mean_3h"] = df[c].shift(1).rolling(6, min_periods=6).mean()

feat.to_csv("Data/temporal_features.csv", index=False)

manifest = {
    "script": "src/temporal_features.py",
    "output": "Data/temporal_features.csv",
    "source": "Data/data_clean.csv",
    "order": "rows sorted by timestamp (regular 30-min series, one row per timestamp)",
    "formulas": {
        "hour_sin": "sin(2*pi*hour/24), hour includes minutes (e.g. 13.5)",
        "hour_cos": "cos(2*pi*hour/24)",
        "<var>_lag_1": "value of <var> one step (30 min) earlier",
        "<var>_lag_2": "value of <var> two steps (60 min) earlier",
        "<var>_roll_mean_3h": "mean of <var> over the 6 previous steps (t-1..t-6), current row excluded",
    },
    "source_columns": lag_vars,
    "selection_rule": "lag-1 autocorrelation > 0.1, computed on development rows only",
    "lag1_autocorrelation_dev": autocorr,
    "lag_direction": "past only (shift > 0); no future values, target never used",
    "grouping_by_sensor": False,
    "grouping_reason": "each row comes from an effectively random sensor; previous reading of the same "
                       "sensor is irregular in time and correlates ~0.04 (Results/Tables/lead_lag_analysis.csv), "
                       "so lags use the global chronological series",
    "boundary_handling": "first 2 rows have no lag_2 and first 6 rows no rolling mean (NaN); "
                         "they are filled by the median imputer fitted on each training fold",
    "availability_assumption": "at prediction time t, all sensor readings up to t-1 are already received; "
                               "lags of validation/test rows may use earlier rows from other partitions "
                               "because those are past measurements, never labels",
    "n_features": int(feat.shape[1] - 1),
}
with open("Data/temporal_feature_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print(f"Saved temporal_features.csv {feat.shape}; lagged variables: {lag_vars}")
