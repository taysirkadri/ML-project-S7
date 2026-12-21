import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv("Data/data_clean.csv")


numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "row_id"]

categorical_cols = ["environmental_condition", "crop_type", "growth_stage", "sensor_status"]

# ---- VIF per numeric column ----
X_vif = df[numeric_cols].dropna().values
vif_records = []
for i, col in enumerate(numeric_cols):
    y = X_vif[:, i]
    X_others = np.delete(X_vif, i, axis=1)
    X_others = np.column_stack([np.ones(len(X_others)), X_others])
    coef, *_ = np.linalg.lstsq(X_others, y, rcond=None)
    y_pred = X_others @ coef
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    vif = 1.0 / (1.0 - r2) if r2 < 1.0 else np.inf
    vif_records.append({"feature": col, "vif": vif})
vif_df = pd.DataFrame(vif_records)
vif_df.to_csv("Results/Tables/vif.csv", index=False)

# ---- High correlations (|r| > 0.9), Pearson and Spearman ----
corr_p = df[numeric_cols].corr(method="pearson")
corr_s = df[numeric_cols].corr(method="spearman")

high_pairs = []
for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        c1, c2 = numeric_cols[i], numeric_cols[j]
        rp = corr_p.loc[c1, c2]
        rs = corr_s.loc[c1, c2]
        if abs(rp) > 0.9 or abs(rs) > 0.9:
            high_pairs.append({
                "feature_1": c1,
                "feature_2": c2,
                "pearson_r": rp,
                "spearman_r": rs,
            })
high_corr_df = pd.DataFrame(high_pairs)
high_corr_df.to_csv("Results/Tables/high_correlations.csv", index=False)

# ---- Outliers per column: IQR and z-score counts, plus Isolation Forest and LOF totals ----
outlier_records = []
for col in numeric_cols:
    series = df[col].dropna()
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    iqr_count = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
    z_scores = np.abs((series - series.mean()) / series.std(ddof=0))
    z_count = int((z_scores > 3).sum())
    outlier_records.append({
        "column": col,
        "iqr_outliers": iqr_count,
        "zscore_outliers": z_count,
    })
outlier_df = pd.DataFrame(outlier_records)

# Isolation Forest total (numeric matrix)
X_if = df[numeric_cols].dropna().values
if_model = IsolationForest(contamination=0.05, random_state=42)
if_pred = if_model.fit_predict(X_if)
if_total = int((if_pred == -1).sum())

# LOF total (numeric matrix)
lof_model = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
lof_pred = lof_model.fit_predict(X_if)
lof_total = int((lof_pred == -1).sum())

outlier_df.loc["isolation_forest_total"] = {
    "column": "isolation_forest_total",
    "iqr_outliers": if_total,
    "zscore_outliers": np.nan,
}
outlier_df.loc["local_outlier_factor_total"] = {
    "column": "local_outlier_factor_total",
    "iqr_outliers": lof_total,
    "zscore_outliers": np.nan,
}
outlier_df.to_csv("Results/Tables/outliers.csv", index=False)

# ---- Class separability: Fisher ratio per feature, silhouette per class ----
# Fisher ratio: between-class variance / within-class variance, per numeric feature, for the target
target = df["environmental_condition"].astype("category")
classes = target.cat.categories.tolist()

fisher_records = []
for col in numeric_cols:
    series = df[col].dropna()
    overall_mean = series.mean()
    overall_var = series.var(ddof=0)
    between = 0.0
    within = 0.0
    for cls in classes:
        cls_vals = df.loc[target == cls, col].dropna()
        n = len(cls_vals)
        if n == 0:
            continue
        cls_mean = cls_vals.mean()
        cls_var = cls_vals.var(ddof=0) if n > 1 else 0.0
        between += n * (cls_mean - overall_mean) ** 2
        within += (n - 1) * cls_var
    fisher = between / within if within > 0 else np.inf
    fisher_records.append({"feature": col, "fisher_ratio": fisher})
fisher_df = pd.DataFrame(fisher_records)

# Silhouette per class: mean silhouette score of samples belonging to each class
from sklearn.metrics import silhouette_samples

X_sil = df[numeric_cols].dropna()
X_sil_idx = X_sil.index
X_sil = StandardScaler().fit_transform(X_sil)
target_aligned = df.loc[X_sil_idx, "environmental_condition"].astype("category")
le = LabelEncoder()
y = le.fit_transform(target_aligned)
sil_vals = silhouette_samples(X_sil, y)
sil_df = pd.DataFrame({
    "row_id": df.loc[X_sil_idx, "row_id"],
    "environmental_condition": target_aligned.values,
    "silhouette": sil_vals,
})
silhouette_per_class = sil_df.groupby("environmental_condition")["silhouette"].mean().reset_index()
silhouette_per_class.columns = ["environmental_condition", "mean_silhouette"]

fisher_df.to_csv("Results/Tables/class_separability.csv", index=False)
silhouette_per_class.to_csv("Results/Tables/silhouette_per_class.csv", index=False)

# ---- Categorical counts ----
cat_records = []
for col in categorical_cols:
    vc = df[col].value_counts(dropna=False)
    for val, count in vc.items():
        cat_records.append({
            "column": col,
            "category": val,
            "count": int(count),
        })
cat_df = pd.DataFrame(cat_records)
cat_df.to_csv("Results/Tables/categorical_counts.csv", index=False)

# ---- Categorical barplots figure ----
n_cols = len(categorical_cols)
fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 5))
if n_cols == 1:
    axes = [axes]
for ax, col in zip(axes, categorical_cols):
    vc = df[col].value_counts().sort_values(ascending=False)
    ax.bar(vc.index.astype(str), vc.values, color="steelblue", edgecolor="black")
    ax.set_title(col, fontsize=11)
    ax.set_xlabel("Category", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
plt.tight_layout()
plt.savefig("Results/Figures/categorical_barplots.png", dpi=100)
plt.close()

print("Saved vif.csv, high_correlations.csv, outliers.csv, class_separability.csv, silhouette_per_class.csv, categorical_counts.csv, categorical_barplots.png")
