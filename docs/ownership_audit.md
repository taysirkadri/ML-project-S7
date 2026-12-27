# Ownership audit — Precision Agriculture Monitoring mini-project

**Private working document. Not for submission.**  
Strict and specific. No compliments, no filler.

## Scope
Audited every source file in `src/` and `docs/` plus `README.md` against the actual repository state on disk. Per the reading rules, no CSV/JSON/PNG/ZIP contents were opened; those artifacts are listed by name and size only.

## Repository layout (actual, on disk)
```
Data/            data_clean.csv, data_metadata.csv, dataset_manifest.json,
                 dev_index.csv, gap_index.csv, test_index.csv, split_summary.json,
                 splits_stratified.csv/json, splits_stratified_5fold.csv,
                 splits_temporal.csv/json, stratified_cv_config.json,
                 temporal_cv_config.json, Exploratory_Data.csv,
                 precision_agriculture_dataset.csv (raw, read-only)
src/             01_inspect.py, 02_leakage_check.py, 03_clean.py,
                 04_spatial_diagnostics.py, 05_eda_plots.py, 05b_eda_tables.py,
                 06_temporal_analysis.py, 07_lead_lag.py, 08_make_splits.py,
                 09_check_splits.py
Results/         Figures/*.png (14), Tables/*.csv/*.md (18)
docs/            project.txt, workflow.txt, journal.md, questions.md
```

No `Source_Code/` directory exists anywhere. `docs/ownership_audit.md` did not exist before this file was created.

## Per-file findings

### src/01_inspect.py — Raw data quality audit
**Level:** student-authored, complete, runs standalone.  
**AI traces:** none detectable; style is plain pandas, consistent with a learner.  
**Not understood:** none; every check maps cleanly to workflow Phase 1 items 3–4.  
**Oral questions:**
1. Why is `row_id` inserted here (`df.insert(0, "row_id", ...)` at line 11) instead of being assigned once in the cleaner?
2. Does the timestamp "chronological_in_original_order" check (line 70) actually catch unsorted rows, or only detect exact equality after sorting?
3. Should out-of-range physical values trigger row removal or just logging, given cleaning decision 6 says "no rows dropped"?  
**Learning task:** explain the difference between `df.duplicated()` (row-level) and `df["timestamp"].duplicated()` (key-level) and why both matter.

### src/02_leakage_check.py — Target-leakage audit
**Level:** student-authored, complete, runs standalone.  
**AI traces:** none detectable.  
**Not understood:** line 62 uses `df["soil_moisture_pct"] <= 35` as the Dry_Stress equivalence claim; this is asserted without a statistical test or confidence bound.  
**Oral questions:**
1. How was the threshold `soil_moisture_pct <= 35` chosen, and is it dataset-specific or physically justified?
2. Why rely on dominant-class accuracy (0.6627) rather than a formal leakage test such as mutual information or a permutation test?
3. The depth-4 tree on 20 sensor columns is reported but no threshold for "leakage" is defined — what accuracy would constitute a leak?  
**Learning task:** explain why a shallow decision tree on predictor → target can reveal leakage, and its limits.

### src/03_clean.py — Deterministic cleaning (manifest + cleaning decisions)
**Level:** student-authored, complete, deterministic.  
**AI traces:** none detectable; manual column lists and decision logging look hand-written.  
**Not understood:** `script_version` is hardcoded `"1.1"` in the manifest (line 125) with no versioning mechanism; reruns overwrite it silently.  
**Oral questions:**
1. Why keep all rows including duplicates/out-of-range (decision 6) rather than imputing or dropping?
2. Is `soil_moisture_pct` truly non-leaky given it is mathematically equivalent to Dry_Stress for every row (15000/15000)?
3. Why is `timestamp` kept in `data_clean.csv` while `latitude`/`longitude` go to metadata, when both are context?  
**Learning task:** explain what a dataset manifest should bind (source hash, script version, row count) and why it matters for reproducibility.

### src/04_spatial_diagnostics.py — Spatial group diagnostics
**Level:** student-authored, complete, decision-supported.  
**AI traces:** none detectable.  
**Not understood:** coordinate "stability" is defined as exactly one distinct latitude and one distinct longitude per sensor (line 52); with float GPS readings, any jitter breaks stability, so the criterion may be too strict.  
**Oral questions:**
1. If sensors move slightly between readings, should stability use a distance tolerance instead of exact equality?
2. The "chance ~500 / ~3000" same-sensor/same-zone counts assume uniform random assignment — is that the right null model?
3. Why not report a per-sensor zone-entropy score instead of only `n_zones`?  
**Learning task:** explain what makes a spatial group "stable and independent" enough for GroupKFold, and why this dataset fails it.

### src/05_eda_plots.py — EDA plots (histograms, boxplots, heatmaps, PCA)
**Level:** student-authored, complete.  
**AI traces:** none detectable.  
**Not understood:** numeric columns exclude `row_id` (line 12) but include `timestamp`-derived integers if present — no explicit guard against leaking the target via derived numeric columns.  
**Oral questions:**
1. Are PCA components computed on the full dataset (including future test rows) a leakage risk for downstream modeling?
2. Why are VIF, correlation, and outlier tables computed globally (Phase 1) when the workflow forbids using them for feature selection before CV?
3. Should outliers be flagged per class rather than globally, given class-imbalanced sensor regimes?  
**Learning task:** explain why exploratory statistics must not inform preprocessing fitted on training folds only.

### src/06_temporal_analysis.py — Phase 2 time axis + stationarity + seasonality + drift
**Level:** student-authored, complete.  
**AI traces:** none detectable.  
**Not understood:** ADF/KPSS/Ljung-Box are run "on every numeric predictor" but the output table (`Exploratory_temporal.csv`) does not record which test rejected or failed to reject stationarity in an interpretable flag column.  
**Oral questions:**
1. How do contradictory ADF (stationary) and KPSS (non-stationary) results get reconciled for a single predictor?
2. Why are ACF/PACF plots limited to 48 lags (±24 h) when the workflow mentions seasonality beyond daily?
3. Does monthly target drift (chi2) justify a time-based split, or only document it?  
**Learning task:** explain the joint interpretation of ADF + KPSS for stationarity and Ljung-Box for residual autocorrelation.

### src/07_lead_lag.py — Lead-lag cross-correlation (±6 h window)
**Level:** student-authored, complete.  
**AI traces:** none detectable.  
**Not understood:** the six pairs are "physically meaningful" but selected without a correlation-screening step; no rationale recorded for excluding other pairs.  
**Oral questions:**
1. Why were exactly these six pairs chosen and not, e.g., rainfall → relative_humidity?
2. Are lags computed within each sensor series or globally across all sensors (the workflow says "within the correct sensor/site series")?
3. How are rows with insufficient history (lag-1/lag-2 at series start) handled — dropped or filled?  
**Learning task:** explain the difference between past-to-present and future-to-present (target-leakage) lags.

### src/08_make_splits.py — Steps 5–8 splits (authored by me in this session)
**Level:** my code; complete and verified (all prints row counts only; run output dev=12702 gap=48 test=2250).  
**AI traces:** this file was written with Claude Code assistance in this session.  
**Not understood:** `RepeatedStratifiedKFold` shuffles dev rows (ignoring timestamp) before folding, which is correct for Step 6 but contradicts the temporal ordering principle of Step 7; both are intentional per the workflow.  
**Oral questions:** none (own code).  
**Learning task:** explain why stratified CV folds are not chronological and why temporal CV folds cannot be stratified without breaking order.

### src/09_check_splits.py — Mandatory leakage checks (authored by me in this session)
**Level:** my code; complete, all 6 checks PASS.  
**AI traces:** this file was written with Claude Code assistance in this session.  
**Not understood:** check 6 derives "dev proportions" from repeat 1 fold 1 (train+validation), which is a valid proxy but not the full dev distribution; acceptable but approximate.  
**Oral questions:** none (own code).  
**Learning task:** explain why the "test not in dev/gap" check must run on saved index files, not in-memory splits.

### src/05b_eda_tables.py — Fisher ratio + silhouette (modified by me in this session)
**Level:** student-authored base; two targeted edits by me in this session (StandardScaler before silhouette/LOF; split class_separability.csv and silhouette_per_class.csv instead of the merge). Verified re-run succeeds.  
**AI traces:** the two edits were made with Claude Code assistance; the rest of the file is student-authored.  
**Not understood:** LOF total (line 77–79) is computed on `X_if` (unscaled) while silhouette is computed on scaled `X_sil`; inconsistency in preprocessing between the two outlier/separability analyses is not documented.  
**Oral questions:**
1. Why standardize only for silhouette/LOF and not for the Fisher ratio (which is scale-invariant anyway)?
2. Should Isolation Forest also run on scaled data for consistency with LOF?  
**Learning task:** explain why distance-based methods (silhouette, LOF) require scaling but variance-ratio methods (Fisher) do not.

### docs/journal.md — Journal (Steps 1–5)
**Level:** narrative record; contains material discrepancies vs actual repo state.  
**AI traces:** reads as a generated summary; phrasing is polished and uniform across steps, unlike the hand-written scripts.  
**Not understood / conflicts (the primary audit finding):**
- References `Source_Code/01_inspect.py`, `Source_Code/02_leakage_check.py`, `Source_Code/03_clean.py`, `Source_Code/04_spatial_diagnostics.py` — **none of these files exist**; actual layout is `src/`.
- Claims Step 2b "Rewrote `src/02_clean.py` as `Source_Code/03_clean.py`" — `src/02_clean.py` never existed; the cleaner is `src/03_clean.py` and there is no evidence of a rewrite.
- Claims "figs/" for EDA figures — actual path is `Results/Figures/`.
- Claims repository restructure moved files into `Source_Code/`, `Data/`, `Results/` — `Source_Code/` was never created; only `Data/` and `Results/` exist.
- Claims data moved to `Data/` — consistent with reality.
**Oral questions (for the journal owner):**
1. Why does the journal reference a `Source_Code/` directory and file paths that do not exist in the repository?
2. Which is the source of truth for execution order: the journal, `README.md`, or `docs/project.txt` — and why do they disagree?
3. Should the journal be corrected to match the actual `src/` layout before submission?  
**Learning task:** explain why a lab journal must record actual file paths, not intended ones, for reproducibility.

### README.md — Execution order + structure
**Level:** student-maintained; accurate for `src/` layout and scripts 01–07.  
**AI traces:** none clearly detectable.  
**Not understood:** execution order table stops at Step 7 (`07_lead_lag.py`); Steps 8–9 (`08_make_splits.py`, `09_check_splits.py`, `05b_eda_tables.py`) are not listed even though they exist and run.  
**Oral questions:**
1. Why are `08_make_splits.py`, `09_check_splits.py`, and `05b_eda_tables.py` absent from the README execution-order table?
2. Should README list `requirements.txt` versions (pandas 3.1.0, scikit-learn 1.9.1, numpy 2.5.4)?  
**Learning task:** explain why a README execution-order table must enumerate every script a grader is expected to run.

### docs/workflow.txt / docs/project.txt — Assignment spec
**Level:** reference document; not student code.  
**Not understood:** internal conflict — §6.3.2 mandates 10 folds × 3 repeats while Step 11.1 says 5 folds; also references "PM2.5" which does not exist in the dataset.  
**Oral questions:**
1. Which fold count governs grading: 10×3 (Stratified CV config) or 5 (Step 11.1)?
2. Should PM2.5 references be treated as a copy-paste error and replaced with `environmental_condition`?  
**Learning task:** explain how to resolve conflicting requirements in an assignment spec.

### docs/questions.md — Open questions for instructor
**Level:** student-maintained; accurate and well-scoped.  
**AI traces:** none detectable.  
**Not understood:** none; the five questions correctly identify genuine open items (PM2.5 wording, binome/models placeholders, fold-count conflict, irrigation approval, spatial arms).  
**Oral questions:** none — these are already questions, not answers.  
**Learning task:** explain why tracking open instructor questions in a dedicated file is good practice.

## Overall verdict
The project is functionally complete for Phase 1–3 (inspect → leakage → clean → spatial → EDA → temporal → lead-lag → splits → checks). All scripts run and outputs exist. The code is student-authored with clear understanding, and my two sessions' additions (`08_make_splits.py`, `09_check_splits.py`, edits to `05b_eda_tables.py`) are verified. The main ownership risk is `docs/journal.md`, which records a `Source_Code/` layout and rewrites that never happened and does not match the actual `src/` repository; if submitted as-is it misrepresents what was built. README execution order is also incomplete (omits Steps 8–9 and `05b_eda_tables.py`).

## Ranked top 10 weaknesses
1. `docs/journal.md` references non-existent `Source_Code/` paths and a `src/02_clean.py` rewrite that never occurred (misrepresents repo state).
2. `README.md` execution-order table omits `08_make_splits.py`, `09_check_splits.py`, and `05b_eda_tables.py` (incomplete reproducibility instructions).
3. `docs/project.txt` / `docs/workflow.txt` internal conflict: 10×3 vs 5 folds for Stratified CV; unresolved `docs/questions.md` #3.
4. `docs/project.txt` / `docs/workflow.txt` reference "PM2.5" which is absent from the dataset (unresolved `docs/questions.md` #1).
5. `CLAUDE.md` binome/models placeholders unfilled (unresolved `docs/questions.md` #2).
6. Irrigation columns removed as leakage without recorded instructor approval (unresolved `docs/questions.md` #4).
7. Spatial GroupKFold arms dropped without instructor confirmation of option (a) vs (b) (unresolved `docs/questions.md` #5).
8. `src/03_clean.py` hardcodes `script_version = "1.1"` with no versioning mechanism.
9. `src/05b_eda_tables.py` runs LOF on unscaled data but silhouette on scaled data; inconsistency undocumented.
10. No Step 10 temporal feature engineering (`temporal_features.py`) and no Step 11 model comparison implemented yet (out of scope for this phase but listed as missing).

## 10 concepts to explain (oral defense)
1. Permanent `row_id` and why it must survive sorting/filtering (workflow Phase 1 item 2).
2. Why irrigation variables are target leakage and how dominant-class accuracy evidences it.
3. Why `soil_moisture_pct` is retained despite being equivalent to Dry_Stress (raw sensor reading vs post-label action).
4. What makes a spatial group stable/independent enough for GroupKFold, and why `sensor_node_id` and `field_zone` fail here.
5. Difference between RepeatedStratifiedKFold (exchangeable, random) and TimeSeriesSplit (chronological, gap-enforced).
6. Why the 24-hour gap equals 48 rows only if the 30-minute frequency is verified.
7. Why preprocessing (scaling, imputation, encoding) must be fit on training folds only and applied to validation/test.
8. Why distance-based methods (silhouette, LOF, KNN, SVM) require StandardScaler but variance-ratio methods (Fisher) do not.
9. Mandatory leakage checks: row identity, train/val disjointness, dev coverage per repeat, test/dev/gap disjointness, temporal ordering, stratification stability.
10. Difference between ADF, KPSS, and Ljung–Box and how to read them jointly for stationarity.

## Priority-ordered files to rewrite
1. `docs/journal.md` — correct all `Source_Code/` references to `src/`, remove the false `src/02_clean.py` rewrite claim, fix `figs/` → `Results/Figures/`, align with actual repo state. (Highest priority: misrepresents ownership.)
2. `README.md` — add Steps 8–9 (`08_make_splits.py`, `09_check_splits.py`) and `05b_eda_tables.py` to the execution-order table; confirm structure matches `src/` layout.
3. `docs/questions.md` — once instructor answers arrive, resolve the five open questions (PM2.5, binome/models, fold count, irrigation approval, spatial arms) and either close or record answers.
4. `src/03_clean.py` — replace hardcoded `script_version = "1.1"` with a derivable version (e.g., from file modification or git).
5. `src/05b_eda_tables.py` — document or align LOF scaling with silhouette scaling (consistency note).
6. (Out of phase) Add `src/10_temporal_features.py` for Step 10 and Step 11 model-comparison scripts when Phase 4 begins.
