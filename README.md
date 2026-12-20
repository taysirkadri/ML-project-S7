# Precision Agriculture Monitoring — Part 1 (Data Preparation & Diagnostics)

machine learning Mini-Project  
**Task:** Multi-class classification of `environmental_condition` from IoT agricultural sensor data.  
**Random seed:** `42` (fixed across all stochastic checks).

## Project Scope (Current Phase)

This repository currently implements initial data auditing, target-leakage verification, deterministic cleaning, exploratory diagnostics, and spatial group validation:

1. **Read-only inspection** of the raw dataset (schema, types, class distribution, missing values, duplicates, physical range checks, and timestamp regularity).
2. **Target-leakage audit** verifying that irrigation variables act as post-label proxies for `environmental_condition`.
3. **Deterministic cleaning** with permanent `row_id` tracking and metadata separation (no imputation, scaling, resampling, or feature selection applied yet).
4. **Spatial diagnostics** assessing whether `sensor_node_id` or `field_zone` support valid `GroupKFold` cross-validation.
5. **EDA plots** producing histograms, boxplots, Pearson/Spearman heatmaps, and PCA visualization.

## Setup

```bash
pip install -r requirements.txt
```

## Execution Order

Run scripts from the project root in this exact order:

| Step | Script | Inputs | Outputs |
|------|--------|--------|---------|
| 1 | `python src/01_inspect.py` | `Data/precision_agriculture_dataset.csv` | `Results/Tables/data_quality_report.csv` |
| 2 | `python src/02_leakage_check.py` | `Data/precision_agriculture_dataset.csv` | Console output (crosstabs, trees) |
| 3 | `python src/03_clean.py` | `Data/precision_agriculture_dataset.csv` | `Data/data_clean.csv`, `Data/data_metadata.csv`, `Data/dataset_manifest.json`, `Data/Exploratory_Data.csv`, `Results/Tables/cleaning_decisions.csv`, `Results/Tables/class_distribution.csv`, `Results/Figures/class_distribution.png` |
| 4 | `python src/04_spatial_diagnostics.py` | `Data/data_clean.csv`, `Data/data_metadata.csv` | `Results/Tables/spatial_diagnostics.csv`, `Results/Tables/sensor_zone_cross_tab.csv`, `Results/Tables/spatial_group_decision.md` |
| 5 | `python src/05_eda_plots.py` | `Data/data_clean.csv` | `Results/Figures/histograms.png`, `boxplots.png`, `pearson_heatmap.png`, `spearman_heatmap.png`, `pca_plot.png` |
| 6 | `python src/06_temporal_analysis.py` | `Data/data_clean.csv` | `Results/Tables/Exploratory_temporal.csv`, `Results/Figures/timestamp_checks.png`, `variables_over_time.png`, `acf_pacf.png`, `seasonality_mesure.png`, `date_per_hour.png`, `target_drift_mesure.png` |
| 7 | `python src/07_lead_lag.py` | `Data/data_clean.csv`, `Data/data_metadata.csv` | `Results/Tables/lead_lag_analysis.csv`, `Results/Figures/lead_lag_plot.png` |

> **Note:** Scripts must be run from the project root.

## Repository Structure

```text
project/
├── Data/
│   ├── precision_agriculture_dataset.csv   # Raw dataset (read-only, unmodified)
│   ├── data_clean.csv                      # Cleaned dataset (row_id, timestamp, target, 20 sensor features)
│   ├── data_metadata.csv                   # Audit metadata (row_id, sensor_node_id, field_zone, lat, lon)
│   ├── dataset_manifest.json               # Dataset schema, counts, and cleaning manifest
│   └── Exploratory_Data.csv                # Numeric summary statistics (skew, kurtosis, quartiles)
├── src/
│   ├── 01_inspect.py                       # Raw data quality audit
│   ├── 02_leakage_check.py                 # Crosstabs and shallow trees for leakage verification
│   ├── 03_clean.py                         # Deterministic cleaning and manifest generation
│   ├── 04_spatial_diagnostics.py           # Sensor/zone stability and overlap analysis
│   ├── 05_eda_plots.py                     # EDA figures: histograms, boxplots, heatmaps, PCA
│   ├── 06_temporal_analysis.py             # Phase 2 Steps 1 & 3: time axis, ACF/PACF, ADF/KPSS/Ljung-Box, seasonality, drift
│   └── 07_lead_lag.py                      # Phase 2 Step 4: cross-correlation within ±6 h
├── Results/
│   ├── Figures/                            # Class distribution, histograms, boxplots, heatmaps, PCA
│   └── Tables/                             # Quality report, cleaning decisions, spatial diagnostics
├── docs/                                   # Project notes, journal, and open questions
├── Report/                                 # Technical report (to be added)
├── Presentation/                           # Slides (to be added)
├── requirements.txt                        # Python dependencies
└── README.md
```