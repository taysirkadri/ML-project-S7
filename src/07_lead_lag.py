import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("Data/data_clean.csv").merge(pd.read_csv("Data/data_metadata.csv"), on="row_id")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df = df.sort_values("timestamp").reset_index(drop=True)

max_lag = 12  # ±6 hours at 30-minute steps
# Physically meaningful (driver -> response) pairs
pairs = [
    ("solar_radiation_w_m2", "air_temperature_c"),
    ("air_temperature_c", "soil_temperature_c"),
    ("air_temperature_c", "relative_humidity_pct"),
    ("solar_radiation_w_m2", "evapotranspiration_mm"),
    ("relative_humidity_pct", "leaf_wetness_pct"),
    ("rainfall_mm", "soil_moisture_pct"),
]

rows = []
for x, y in pairs:
    # Global chronological series: corr(x[t-k], y[t]); k>0 = x from the past, k<0 = x from the future
    corrs = {k: df[y].corr(df[x].shift(k)) for k in range(-max_lag, max_lag + 1)}
    best = max(range(1, max_lag + 1), key=lambda k: abs(corrs[k]))
    if abs(corrs[best]) < 0.1:  # no meaningful past relationship
        best = None
    for k, r in corrs.items():
        direction = "future-to-present (NOT allowed)" if k < 0 else ("contemporaneous" if k == 0 else "past-to-present")
        rows.append({
            "variable_pair": f"{x} -> {y}", "series": "global", "lag_steps": k, "lag_hours": k / 2,
            "correlation": round(r, 4), "direction": direction, "future_directed": k < 0,
            "selected_lag": k == best,
            "interpretation": ("strongest past lag within 6 h" if k == best else
                               "no past lag with |r| >= 0.1" if best is None and k == 1 else ""),
        })
    # Same pair, previous observation of the same sensor (irregular spacing)
    g = df.groupby("sensor_node_id")[x]
    for k in (1, 2):
        rows.append({
            "variable_pair": f"{x} -> {y}", "series": "within_sensor", "lag_steps": k, "lag_hours": None,
            "correlation": round(df[y].corr(g.shift(k)), 4), "direction": "past-to-present",
            "future_directed": False, "selected_lag": False,
            "interpretation": "previous reading of the same sensor (irregular spacing): near-zero, so lags are not computed per sensor",
        })

out = pd.DataFrame(rows)
out.to_csv("Results/Tables/lead_lag_analysis.csv", index=False)

# Plot
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (x, y) in zip(axes.ravel(), pairs):
    d = out[(out["variable_pair"] == f"{x} -> {y}") & (out["series"] == "global")]
    ax.bar(d["lag_hours"], d["correlation"], width=0.4,
           color=["lightgray" if f else "tab:blue" for f in d["future_directed"]])
    sel = d[d["selected_lag"]]
    ax.bar(sel["lag_hours"], sel["correlation"], width=0.4, color="tab:red", label="selected past lag")
    ax.axvspan(-6.25, -0.25, color="gray", alpha=0.1, label="future (not allowed)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_title(f"{x}\n-> {y}", fontsize=8)
    ax.set_xlabel("Lag of driver (hours, + = past)")
    ax.set_ylim(-1, 1)
axes[0, 0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("Results/Figures/lead_lag_plot.png", dpi=100)
plt.close()

print(out[out["selected_lag"]][["variable_pair", "lag_steps", "correlation"]].to_string(index=False))
print(out[out["series"] == "within_sensor"][["variable_pair", "lag_steps", "correlation"]].to_string(index=False))
