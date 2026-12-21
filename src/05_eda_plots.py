import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("Data/data_clean.csv")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
numeric_cols = [c for c in numeric_cols if c != "row_id"]

# 1. Histograms
fig, axes = plt.subplots(5, 5, figsize=(16, 14))
axes = axes.ravel()
for i, col in enumerate(numeric_cols):
    ax = axes[i]
    ax.hist(df[col].dropna(), bins=30, edgecolor="black", alpha=0.7)
    ax.set_title(col, fontsize=8)
    ax.set_xlabel(col, fontsize=7)
    ax.set_ylabel("Count", fontsize=7)
    ax.tick_params(labelsize=6)
for j in range(len(numeric_cols), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig("Results/Figures/histograms.png", dpi=100)
plt.close()

# 2. Boxplots
fig, axes = plt.subplots(5, 5, figsize=(16, 14))
axes = axes.ravel()
for i, col in enumerate(numeric_cols):
    ax = axes[i]
    ax.boxplot(df[col].dropna(), vert=True, showfliers=False)
    ax.set_title(col, fontsize=8)
    ax.set_xlabel(col, fontsize=7)
    ax.set_ylabel("Value", fontsize=7)
    ax.tick_params(labelsize=6)
for j in range(len(numeric_cols), len(axes)):
    axes[j].set_visible(False)
plt.tight_layout()
plt.savefig("Results/Figures/boxplots.png", dpi=100)
plt.close()

# 3. Pearson correlation heatmap
corr_pearson = df[numeric_cols].corr(method="pearson")
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr_pearson, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=90, fontsize=7)
ax.set_yticklabels(numeric_cols, fontsize=7)
ax.set_title("Pearson Correlation", fontsize=12)
plt.tight_layout()
plt.savefig("Results/Figures/pearson_heatmap.png", dpi=100)
plt.close()

# 4. Spearman correlation heatmap
corr_spearman = df[numeric_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(corr_spearman, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax.set_xticks(range(len(numeric_cols)))
ax.set_yticks(range(len(numeric_cols)))
ax.set_xticklabels(numeric_cols, rotation=90, fontsize=7)
ax.set_yticklabels(numeric_cols, fontsize=7)
ax.set_title("Spearman Correlation", fontsize=12)
plt.tight_layout()
plt.savefig("Results/Figures/spearman_heatmap.png", dpi=100)
plt.close()

# 5. PCA plot
X = df[numeric_cols].values
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=df["environmental_condition"].astype("category").cat.codes, alpha=0.6, s=10, cmap="tab10")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)")
ax.set_title("PCA of Numeric Features (StandardScaler, random_state=42)")
legend1 = ax.legend(*scatter.legend_elements(), title="Class", loc="upper right")
ax.add_artist(legend1)
plt.tight_layout()
plt.savefig("Results/Figures/pca_plot.png", dpi=100)
plt.close()

print("Saved histograms.png, boxplots.png, pearson_heatmap.png, spearman_heatmap.png, pca_plot.png")