# Precision Agriculture Monitoring — Part 1 (Phases 1–4)

Machine learning mini-project.
**Task:** multi-class classification of `environmental_condition` (5 classes: Adverse, Dry_Stress, Heat_Stress, High_Humidity, Optimal) from IoT agricultural sensor data.
**Assigned model:** Logistic Regression.
**Random seed:** `42` everywhere.

## Contents

| Phase | What it does |
|-------|--------------|
| 1. Data preparation | Inspection, leakage audit (irrigation columns removed), deterministic cleaning with a permanent `row_id`, metadata separation, descriptive EDA |
| 2. Temporal & spatial analysis | Time-axis regularity, sensor/zone diagnostics, ACF/PACF, ADF/KPSS/Ljung–Box, seasonality, target drift, lead–lag (±6 h) |
| 3. Splits | Chronological development / 48-row gap / final test; Stratified K-Fold (10×3 and 5×1), TimeSeriesSplit (5 folds, gap 48), GroupKFold by sensor and by zone; leakage checks |
| 4. Modelling | Temporal features; Logistic Regression in a leak-free Pipeline, 5 preprocessing configurations × 4 validation strategies |

## Input data

- Raw dataset: `Data/precision_agriculture_dataset.csv` (15 000 rows, 32 columns; never modified; SHA-256 stored in `Data/dataset_manifest.json`).
- Target column: `environmental_condition`.
- Timestamp column: `timestamp` (regular 30-minute series, 2024-01-01 → 2024-11-08).

## Setup

Tested with **Python 3.13.5** on macOS.

```bash
pip install -r requirements.txt
```

## Execution order

Run every command from the project root (the folder containing this README), in this order:

| # | Command | Outputs |
|---|---------|---------|
| 1 | `python src/01_inspect.py` | `Results/Tables/data_quality_report.csv` |
| 2 | `python src/02_leakage_check.py > Results/Tables/leakage_check.txt` | `Results/Tables/leakage_check.txt` (crosstabs, shallow trees) |
| 3 | `python src/03_clean.py` | `Data/data_clean.csv`, `Data/data_metadata.csv`, `Data/dataset_manifest.json`, `Data/Exploratory_Data.csv`, `Results/Tables/cleaning_decisions.csv`, `Results/Tables/class_distribution.csv`, `Results/Figures/class_distribution.png` |
| 4 | `python src/04_spatial_diagnostics.py` | `Results/Tables/spatial_diagnostics.csv`, `sensor_zone_cross_tab.csv`, `spatial_group_decision.md` |
| 5 | `python src/05_eda_plots.py` | `Results/Figures/histograms.png`, `boxplots.png`, `pearson_heatmap.png`, `spearman_heatmap.png`, `pca_plot.png` |
| 6 | `python src/05b_eda_tables.py` | `Results/Tables/vif.csv`, `high_correlations.csv`, `outliers.csv`, `class_separability.csv`, `silhouette_per_class.csv`, `categorical_counts.csv`, `Results/Figures/categorical_barplots.png` |
| 7 | `python src/06_temporal_analysis.py` | `Results/Tables/Exploratory_temporal.csv`, `Results/Figures/timestamp_checks.png`, `variables_over_time.png`, `acf_pacf.png`, `seasonality_mesure.png`, `date_per_hour.png`, `target_drift_mesure.png` |
| 8 | `python src/07_lead_lag.py` | `Results/Tables/lead_lag_analysis.csv`, `Results/Figures/lead_lag_plot.png` |
| 9 | `python src/08_make_splits.py` | `Data/dev_index.csv`, `gap_index.csv`, `test_index.csv`, `split_summary.json`, `splits_stratified.csv/.json`, `splits_stratified_5fold.csv`, `stratified_cv_config.json`, `splits_temporal.csv/.json`, `temporal_cv_config.json`, `splits_spatial.csv/.json`, `spatial_cv_config.json`, `Results/Tables/stratified_class_counts.csv`, `temporal_fold_summary.csv`, `temporal_class_counts.csv` |
| 10 | `python src/09_check_splits.py` | `Results/Tables/split_checks.csv` (7 mandatory leakage checks) |
| 11 | `python src/temporal_features.py` | `Data/temporal_features.csv`, `Data/temporal_feature_manifest.json` |
| 12 | `python src/10_cross_validation.py` | `Data/experiment_config.json`, `Results/Tables/fold_metrics.csv`, `fold_predictions.csv`, `compare_cv_results.csv`, `Results/Figures/confusion_matrix.png`, `cv_results_comparison.png` (~1–2 min) |

The final test set (`Data/test_index.csv`) is held out and is not used in Part 1.

## Repository structure

```text
ML-project-S7/
├── README.md
├── requirements.txt
├── src/               # All scripts, run in the order above
├── Data/              # Raw data, cleaned data, metadata, manifests, split indices, configs (CSV/JSON)
├── Results/
│   ├── Figures/       # All generated figures (PNG)
│   └── Tables/        # Diagnostics, checks and evaluation CSVs
└── docs/              # Assignment text, journal, open questions (not submitted)
```
