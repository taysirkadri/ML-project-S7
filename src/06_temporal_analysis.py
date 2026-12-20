import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

df = pd.read_csv("Data/data_clean.csv")
target = "environmental_condition"
expected = pd.Timedelta(minutes=30)
rows = []  # section, variable, item, value, p_value, lag, interpretation


def add(section, variable, item, value, p_value=None, lag=None, interpretation=""):
    rows.append({"section": section, "variable": variable, "item": item, "value": value,
                 "p_value": p_value, "lag": lag, "interpretation": interpretation})


# Step 1: time axis 
df["timestamp"] = pd.to_datetime(df["timestamp"])
in_order = bool(df["timestamp"].is_monotonic_increasing)
df = df.sort_values("timestamp").reset_index(drop=True)
diffs = df["timestamp"].diff().dropna()
n_dup = int(df["timestamp"].duplicated().sum())
irregular = diffs[diffs != expected]
missing_intervals = int(sum(d // expected - 1 for d in irregular if d > expected))
per_day = df.set_index("timestamp").resample("D").size()
sparse_days = per_day[per_day < 48]

add("time_axis", "timestamp", "n_timestamps", len(df))
add("time_axis", "timestamp", "min", str(df["timestamp"].min()))
add("time_axis", "timestamp", "max", str(df["timestamp"].max()))
add("time_axis", "timestamp", "chronological_in_original_order", in_order)
add("time_axis", "timestamp", "duplicate_timestamps", n_dup)
add("time_axis", "timestamp", "observed_intervals_min",
    ";".join(f"{int(k.total_seconds() // 60)}min x{v}" for k, v in diffs.value_counts().items()))
add("time_axis", "timestamp", "irregular_gaps", len(irregular))
add("time_axis", "timestamp", "missing_intervals", missing_intervals)
add("time_axis", "timestamp", "regular_30min", len(irregular) == 0 and n_dup == 0,
    interpretation="True means every consecutive step is exactly 30 min, so 48 rows = 24 h.")
add("time_axis", "timestamp", "days_with_fewer_than_48_obs", len(sparse_days),
    interpretation=";".join(f"{d.date()}={n}" for d, n in sparse_days.items()) or "none")

fig, axes = plt.subplots(2, 1, figsize=(12, 6))
axes[0].plot(df["timestamp"].iloc[1:], diffs.dt.total_seconds() / 60, lw=0.8)
axes[0].axhline(30, color="red", ls="--", lw=0.8, label="expected 30 min")
axes[0].set_ylabel("Interval (min)")
axes[0].set_title("Time between consecutive observations")
axes[0].legend()
axes[1].plot(per_day.index, per_day.values, lw=0.8)
axes[1].axhline(48, color="red", ls="--", lw=0.8, label="expected 48 / day")
axes[1].set_ylabel("Observations per day")
axes[1].set_title("Daily observation count")
axes[1].legend()
plt.tight_layout()
plt.savefig("Results/Figures/timestamp_checks.png", dpi=100)
plt.close()

# Step 3: temporal dependencies and cycles
selected = ["air_temperature_c", "relative_humidity_pct", "solar_radiation_w_m2", "soil_moisture_pct"]
numeric = [c for c in df.select_dtypes(include=[np.number]).columns if c != "row_id"]
df["hour"] = df["timestamp"].dt.hour
df["month"] = df["timestamp"].dt.to_period("M").astype(str)

# Important variables over time (daily mean)
daily = df.set_index("timestamp")[selected].resample("D").mean()
fig, axes = plt.subplots(len(selected), 1, figsize=(12, 9), sharex=True)
for ax, c in zip(axes, selected):
    ax.plot(daily.index, daily[c], lw=0.8)
    ax.set_title(f"{c} (daily mean)", fontsize=9)
plt.tight_layout()
plt.savefig("Results/Figures/variables_over_time.png", dpi=100)
plt.close()

# ACF / PACF (48 lags = 24 h)
fig, axes = plt.subplots(len(selected), 2, figsize=(12, 12))
for i, c in enumerate(selected):
    plot_acf(df[c], lags=48, ax=axes[i, 0], title=f"ACF {c}")
    plot_pacf(df[c], lags=48, ax=axes[i, 1], title=f"PACF {c}", method="ywm")
plt.tight_layout()
plt.savefig("Results/Figures/acf_pacf.png", dpi=100)
plt.close()

# ADF, KPSS, Ljung-Box on every numeric predictor
for c in numeric:
    x = df[c].values
    adf_stat, adf_p, adf_lag, *_ = adfuller(x, autolag="AIC")
    add("stationarity", c, "ADF", round(adf_stat, 4), round(adf_p, 4), adf_lag,
        "p<0.05: reject unit root (stationary)" if adf_p < 0.05 else "p>=0.05: unit root not rejected")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # KPSS p-value is truncated to [0.01, 0.10]
        k_stat, k_p, k_lag, _ = kpss(x, regression="c", nlags="auto")
    add("stationarity", c, "KPSS", round(k_stat, 4), round(k_p, 4), k_lag,
        "p<0.05: reject level stationarity" if k_p < 0.05 else "p>=0.05: level stationarity not rejected")
    lb = acorr_ljungbox(x, lags=[48])
    lb_p = float(lb["lb_pvalue"].iloc[0])
    acf1 = df[c].autocorr(1)
    add("autocorrelation", c, "Ljung-Box", round(float(lb["lb_stat"].iloc[0]), 2), round(lb_p, 4), 48,
        f"lag-1 autocorr={acf1:.3f}; " + ("p<0.05: autocorrelated (not white noise)" if lb_p < 0.05
                                         else "p>=0.05: no evidence of autocorrelation"))

# Hourly (daily-cycle) profiles
prof = df.groupby("hour")[selected].agg(["mean", "std"])
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, c in zip(axes.ravel(), selected):
    m, s = prof[(c, "mean")], prof[(c, "std")]
    ax.plot(m.index, m, marker="o")
    ax.fill_between(m.index, m - s, m + s, alpha=0.2)
    ax.set_title(f"{c} by hour (mean ± std)", fontsize=9)
    ax.set_xlabel("Hour of day")
    ax.set_xticks(range(0, 24, 3))
plt.tight_layout()
plt.savefig("Results/Figures/seasonality_mesure.png", dpi=100)
plt.close()
for c in selected:
    m = prof[(c, "mean")]
    add("seasonality", c, "hourly_mean_range", round(float(m.max() - m.min()), 3), lag=None,
        interpretation=f"peak hour {int(m.idxmax())}, low hour {int(m.idxmin())}")

# Observation counts and class shares by hour
by_hour = pd.crosstab(df["hour"], df[target], normalize="index")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
df["hour"].value_counts().sort_index().plot.bar(ax=axes[0])
axes[0].set_title("Observations per hour of day")
axes[0].set_xlabel("Hour")
by_hour.plot.bar(stacked=True, ax=axes[1], width=0.9)
axes[1].set_title("Target class share by hour of day")
axes[1].set_xlabel("Hour")
axes[1].legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig("Results/Figures/date_per_hour.png", dpi=100)
plt.close()
chi2, p, dof, _ = chi2_contingency(pd.crosstab(df["hour"], df[target]))
add("seasonality", target, "chi2_hour_vs_class", round(chi2, 2), round(p, 4),
    interpretation="p<0.05: class mix depends on hour of day" if p < 0.05 else "p>=0.05: no hourly dependence")

# Target drift across months
by_month = pd.crosstab(df["month"], df[target], normalize="index")
ax = by_month.plot.bar(stacked=True, figsize=(12, 5), width=0.9)
ax.set_title("Target class share by month (temporal drift)")
ax.set_ylabel("Proportion")
ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
plt.tight_layout()
plt.savefig("Results/Figures/target_drift_mesure.png", dpi=100)
plt.close()
chi2, p, dof, _ = chi2_contingency(pd.crosstab(df["month"], df[target]))
add("drift", target, "chi2_month_vs_class", round(chi2, 2), round(p, 4),
    interpretation=("p<0.05: class mix changes across months" if p < 0.05 else
                    "p>=0.05: no evidence of drift across months")
    + "; a test on the past does not prove the future will behave the same")
for cls in by_month.columns:
    add("drift", target, f"share_{cls}_min_max",
        f"{by_month[cls].min():.3f}-{by_month[cls].max():.3f}")

pd.DataFrame(rows).to_csv("Results/Tables/Exploratory_temporal.csv", index=False)
print("Saved Exploratory_temporal.csv and 6 figures; regular_30min =", len(irregular) == 0 and n_dup == 0)
