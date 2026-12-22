import pandas as pd

df = pd.read_csv("Data/data_clean.csv")
md = pd.read_csv("Data/data_metadata.csv")
target = "environmental_condition"

m = df.merge(md, on="row_id", how="left")
n_rows = len(m)
n_sensors = int(m["sensor_node_id"].nunique())
n_zones = int(m["field_zone"].nunique())

sensors_per_zone = m.groupby("field_zone")["sensor_node_id"].nunique()
zones_per_sensor = m.groupby("sensor_node_id")["field_zone"].nunique()

coord = m.groupby("sensor_node_id").agg(
    n_rows=("row_id", "size"),
    n_zones=("field_zone", "nunique"),
    n_lat=("latitude", "nunique"),
    n_lon=("longitude", "nunique"),
)

# Check class purity per sensor
ct = pd.crosstab(m["sensor_node_id"], m[target])
purity = ct.max(axis=1) / ct.sum(axis=1)

# Check consecutive rows with the same sensor or zone
same_sensor = int((m["sensor_node_id"] == m["sensor_node_id"].shift(1)).sum())
same_zone = int((m["field_zone"] == m["field_zone"].shift(1)).sum())

zone_bounds = m.groupby("field_zone").agg(
    lat_min=("latitude", "min"),
    lat_max=("latitude", "max"),
    lon_min=("longitude", "min"),
    lon_max=("longitude", "max"),
)

# Count other groups whose lat/lon bounding box overlaps this group's box
def n_overlaps(col):
    b = m.groupby(col).agg(a=("latitude", "min"), b=("latitude", "max"), c=("longitude", "min"), d=("longitude", "max"))
    out = {}
    for g, r in b.iterrows():
        o = b[(b.index != g) & (b["a"] <= r["b"]) & (b["b"] >= r["a"]) & (b["c"] <= r["d"]) & (b["d"] >= r["c"])]
        out[g] = len(o)
    return out

sensor_overlap = n_overlaps("sensor_node_id")
zone_overlap = n_overlaps("field_zone")

# Build diagnostic table for sensors and zones
rows = []
for sensor, g in m.groupby("sensor_node_id"):
    stable = g["latitude"].nunique() == 1 and g["longitude"].nunique() == 1
    rows.append({
        "candidate_group": "sensor_node_id",
        "group_id": sensor,
        "n_observations": len(g),
        "n_zones": int(g["field_zone"].nunique()),
        "n_distinct_latitude": int(g["latitude"].nunique()),
        "n_distinct_longitude": int(g["longitude"].nunique()),
        "coordinate_stability": "stable" if stable else "unstable",
        "sensor_to_zone_mapping": ";".join(sorted(g["field_zone"].unique())),
        "n_overlapping_groups": sensor_overlap[sensor],
        "lat_min": round(float(g["latitude"].min()), 6),
        "lat_max": round(float(g["latitude"].max()), 6),
        "lon_min": round(float(g["longitude"].min()), 6),
        "lon_max": round(float(g["longitude"].max()), 6),
    })

for zone, g in m.groupby("field_zone"):
    rows.append({
        "candidate_group": "field_zone",
        "group_id": zone,
        "n_observations": len(g),
        "n_zones": 1,
        "n_distinct_latitude": int(g["latitude"].nunique()),
        "n_distinct_longitude": int(g["longitude"].nunique()),
        "coordinate_stability": "stable" if g["latitude"].nunique() == 1 and g["longitude"].nunique() == 1 else "unstable",
        "sensor_to_zone_mapping": f"{g['sensor_node_id'].nunique()} sensors",
        "n_overlapping_groups": zone_overlap[zone],
        "lat_min": round(float(g["latitude"].min()), 6),
        "lat_max": round(float(g["latitude"].max()), 6),
        "lon_min": round(float(g["longitude"].min()), 6),
        "lon_max": round(float(g["longitude"].max()), 6),
    })

spatial_diagnostics = pd.DataFrame(rows)
spatial_diagnostics.to_csv("Results/Tables/spatial_diagnostics.csv", index=False)

cross_tab = pd.crosstab(m["sensor_node_id"], m["field_zone"])
cross_tab.to_csv("Results/Tables/sensor_zone_cross_tab.csv")

majority_class = float(df[target].value_counts(normalize=True).max())
median_purity = float(purity.median())

decision = f"""# Spatial GroupKFold Decision

Checked {n_rows} rows across {n_sensors} sensors and {n_zones} zones.

## Findings
- Every zone has all {n_sensors} sensors ({sensors_per_zone.tolist()}) and every sensor appears in all {n_zones} zones ({sorted(int(v) for v in zones_per_sensor.unique())}).
- Coordinates are not fixed per sensor: each sensor has {int(coord['n_lat'].min())} to {int(coord['n_lat'].max())} different latitudes across {int(coord['n_rows'].min())} to {int(coord['n_rows'].max())} rows.
- All zones overlap in the same lat/lon box (lat {zone_bounds['lat_min'].min():.4f} to {zone_bounds['lat_max'].max():.4f}, lon {zone_bounds['lon_min'].min():.4f} to {zone_bounds['lon_max'].max():.4f}).
- Each sensor's coordinate box overlaps {min(sensor_overlap.values())} to {max(sensor_overlap.values())} of the other {n_sensors - 1} sensors; each zone overlaps {min(zone_overlap.values())} to {max(zone_overlap.values())} of the other {n_zones - 1} zones.
- Consecutive rows rarely keep the same ID: same sensor = {same_sensor}/{n_rows - 1} (random chance ~{round((n_rows - 1) / n_sensors)}), same zone = {same_zone}/{n_rows - 1} (random chance ~{round((n_rows - 1) / n_zones)}).
- Median majority-class share per sensor is {median_purity:.4f} vs global {majority_class:.4f}.

## Decision
A reliable spatial GroupKFold (generalisation to unseen physical locations) is **not possible**: neither `sensor_node_id` nor `field_zone` represents a stable, independent physical location in this dataset.

Step 11 still asks for GroupKFold by `sensor_node_id` and by `field_zone`, so both are **run with a warning** (5 folds each, `Data/splits_spatial.csv`). Their results are reported as generalisation to *unseen sensor IDs* and *unseen zone labels*, not to unseen places. Because sensor IDs and zones carry no location or class structure, these folds are expected to behave like random folds.

## Limitations
- No independent spatial unit exists, so the dataset cannot measure performance at a new field or station.
- GroupKFold by `field_zone` has only 5 groups, so each fold holds out one zone.
"""

with open("Results/Tables/spatial_group_decision.md", "w") as f:
    f.write(decision)

print(f"Saved spatial_diagnostics.csv ({spatial_diagnostics.shape}), sensor_zone_cross_tab.csv ({cross_tab.shape}), spatial_group_decision.md")
