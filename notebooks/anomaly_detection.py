import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

# ── GENERATE SAMPLE DATA ──────────────────────────────────────────────────────

np.random.seed(42)
n = 500

df = pd.DataFrame(
    {
        "transaction_id": [f"T{i:04d}" for i in range(n)],
        "customer_id": [f"C{np.random.randint(1, 50):03d}" for _ in range(n)],
        "amount": np.random.normal(100, 15, n),
        "frequency": np.random.randint(1, 30, n),
    }
)

# Inject 10 clear outliers
df.loc[10, "amount"] = 9999.0
df.loc[25, "amount"] = -500.0
df.loc[50, "amount"] = 8500.0
df.loc[75, "amount"] = 7800.0
df.loc[100, "amount"] = 9200.0
df.loc[150, "amount"] = -800.0
df.loc[200, "amount"] = 8100.0
df.loc[250, "amount"] = 9500.0
df.loc[300, "amount"] = -600.0
df.loc[400, "amount"] = 8800.0

print("Dataset shape:", df.shape)
print("Injected 10 outliers into the data\n")

# ── METHOD 1: Z-SCORE ─────────────────────────────────────────────────────────
# Simple, fast, works well for normally distributed data

print("=== METHOD 1: Z-SCORE ===")

z_scores = np.abs(stats.zscore(df["amount"]))
df["zscore"] = z_scores
df["zscore_anomaly"] = z_scores > 3.0

zscore_count = df["zscore_anomaly"].sum()
print(f"Anomalies detected: {zscore_count}")
print(df[df["zscore_anomaly"]][["transaction_id", "amount", "zscore"]])

# ── METHOD 2: IQR ─────────────────────────────────────────────────────────────
# Robust to skewed distributions — not affected by extreme values

print("\n=== METHOD 2: IQR ===")

Q1 = df["amount"].quantile(0.25)
Q3 = df["amount"].quantile(0.75)
IQR = Q3 - Q1
lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df["iqr_anomaly"] = (df["amount"] < lower) | (df["amount"] > upper)

iqr_count = df["iqr_anomaly"].sum()
print(f"Q1: {Q1:.2f}  Q3: {Q3:.2f}  IQR: {IQR:.2f}")
print(f"Lower bound: {lower:.2f}  Upper bound: {upper:.2f}")
print(f"Anomalies detected: {iqr_count}")
print(df[df["iqr_anomaly"]][["transaction_id", "amount"]])

# ── METHOD 3: ISOLATION FOREST ────────────────────────────────────────────────
# ML-based — handles multivariate, complex patterns
# contamination = expected proportion of anomalies in data

print("\n=== METHOD 3: ISOLATION FOREST ===")

features = ["amount", "frequency"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[features])

iso_forest = IsolationForest(
    n_estimators=100, contamination=0.02, random_state=42  # expect ~2% anomalies
)
df["iso_prediction"] = iso_forest.fit_predict(X_scaled)
df["iso_anomaly"] = df["iso_prediction"] == -1  # -1 = anomaly, 1 = normal

iso_count = df["iso_anomaly"].sum()
print(f"Anomalies detected: {iso_count}")
print(df[df["iso_anomaly"]][["transaction_id", "amount", "frequency"]])

# ── METHOD COMPARISON ─────────────────────────────────────────────────────────

print("\n=== METHOD COMPARISON ===")
print(f"Z-Score anomalies:         {df['zscore_anomaly'].sum()}")
print(f"IQR anomalies:             {df['iqr_anomaly'].sum()}")
print(f"Isolation Forest anomalies:{df['iso_anomaly'].sum()}")

# Anomalies caught by ALL three methods
df["all_methods"] = df["zscore_anomaly"] & df["iqr_anomaly"] & df["iso_anomaly"]
print(f"Caught by all 3 methods:   {df['all_methods'].sum()}")

# ── TIME SERIES ANOMALY DETECTION ─────────────────────────────────────────────
# Decompose into trend/seasonality/residuals — anomalies live in residuals

print("\n=== TIME SERIES DECOMPOSITION ===")

# Generate daily sales data with seasonality
dates = pd.date_range("2024-01-01", periods=365, freq="D")
sales = (
    1000
    + 200 * np.sin(2 * np.pi * np.arange(365) / 7)  # weekly seasonality
    + 100 * np.sin(2 * np.pi * np.arange(365) / 30)  # monthly seasonality
    + np.random.normal(0, 50, 365)  # noise
)

# Inject anomalies
sales[50] = 5000
sales[150] = -500
sales[250] = 4800

ts = pd.Series(sales, index=dates)

# Decompose
result = seasonal_decompose(ts, model="additive", period=7)
residuals = result.resid.dropna()

# Flag residuals beyond 3 std as anomalies
residual_std = residuals.std()
residual_mean = residuals.mean()
ts_anomalies = residuals[np.abs(residuals - residual_mean) > 3 * residual_std]

print(f"Time series anomalies found: {len(ts_anomalies)}")
print(f"Anomaly dates: {ts_anomalies.index.tolist()}")

# ── PLOT ──────────────────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1 — Z-score
axes[0, 0].scatter(
    df.index,
    df["amount"],
    c=df["zscore_anomaly"].map({True: "red", False: "steelblue"}),
    alpha=0.6,
)
axes[0, 0].set_title("Z-Score Anomaly Detection")
axes[0, 0].set_ylabel("Amount")

# Plot 2 — IQR
axes[0, 1].scatter(
    df.index,
    df["amount"],
    c=df["iqr_anomaly"].map({True: "red", False: "steelblue"}),
    alpha=0.6,
)
axes[0, 1].axhline(y=upper, color="orange", linestyle="--", label=f"Upper: {upper:.0f}")
axes[0, 1].axhline(y=lower, color="orange", linestyle="--", label=f"Lower: {lower:.0f}")
axes[0, 1].set_title("IQR Anomaly Detection")
axes[0, 1].legend()

# Plot 3 — Isolation Forest
axes[1, 0].scatter(
    df.index,
    df["amount"],
    c=df["iso_anomaly"].map({True: "red", False: "steelblue"}),
    alpha=0.6,
)
axes[1, 0].set_title("Isolation Forest Anomaly Detection")
axes[1, 0].set_ylabel("Amount")

# Plot 4 — Time series residuals
axes[1, 1].plot(residuals.index, residuals, color="steelblue", alpha=0.7)
axes[1, 1].scatter(
    ts_anomalies.index, ts_anomalies, color="red", zorder=5, label="Anomalies"
)
axes[1, 1].set_title("Time Series Residual Anomalies")
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("reports/anomaly_detection.png")
print("\n✅ Plot saved to reports/anomaly_detection.png")
print("✅ Anomaly detection complete!")
