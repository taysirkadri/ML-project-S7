# Spatial GroupKFold Decision

Checked 15000 rows across 30 sensors and 5 zones.

## Findings
- Every zone has all 30 sensors ([30, 30, 30, 30, 30]) and every sensor appears in all 5 zones ([5]).
- Coordinates are not fixed per sensor: each sensor has 453 to 553 different latitudes across 453 to 553 rows.
- All zones overlap in the same lat/lon box (lat 10.8003 to 13.1997, lon 78.5001 to 80.2998).
- Each sensor's coordinate box overlaps 29 to 29 of the other 29 sensors; each zone overlaps 4 to 4 of the other 4 zones.
- Consecutive rows rarely keep the same ID: same sensor = 497/14999 (random chance ~500), same zone = 2993/14999 (random chance ~3000).
- Median majority-class share per sensor is 0.4247 vs global 0.4255.

## Decision
Do not run GroupKFold by `sensor_node_id` or `field_zone`. Neither represents a stable, independent physical location in this dataset.

We will only use StratifiedKFold and TimeSeriesSplit for cross-validation.
