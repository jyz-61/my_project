import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ── GENERATE DATA ─────────────────────────────────────────────────────────────

np.random.seed(42)
n = 1000

df = pd.DataFrame(
    {
        "age": np.random.randint(18, 70, n),
        "income": np.random.randint(20000, 120000, n),
        "purchase_history": np.random.randint(1, 50, n),
        "days_since_last": np.random.randint(1, 365, n),
    }
)
df["spend_amount"] = (
    df["income"] * 0.02
    + df["purchase_history"] * 30
    - df["days_since_last"] * 2
    + np.random.normal(0, 200, n)
).clip(50, 10000)

features = ["age", "income", "purchase_history", "days_since_last"]
target = "spend_amount"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── MLFLOW EXPERIMENT TRACKING ────────────────────────────────────────────────
# MLflow logs parameters, metrics, and models for every run
# You can compare runs in the MLflow UI

mlflow.set_experiment("customer_spend_prediction")

print("=== MLFLOW EXPERIMENT TRACKING ===")

# Run 1 — Linear Regression
with mlflow.start_run(run_name="linear_regression"):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_lr = LinearRegression()
    model_lr.fit(X_train_scaled, y_train)
    y_pred = model_lr.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log parameters
    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_param("scaler", "StandardScaler")

    # Log metrics
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # Log model
    mlflow.sklearn.log_model(model_lr, "model")

    print(f"Linear Regression — RMSE: {rmse:.2f}  R²: {r2:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")

# Run 2 — Random Forest
with mlflow.start_run(run_name="random_forest"):
    model_rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)
    model_rf.fit(X_train, y_train)
    y_pred = model_rf.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    # Log parameters
    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 10)

    # Log metrics
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("r2", r2)

    # Log feature importances as artifact
    importances = pd.DataFrame(
        {
            "feature": features,
            "importance": model_rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importances.to_csv("reports/feature_importances.csv", index=False)
    mlflow.log_artifact("reports/feature_importances.csv")

    # Log model
    mlflow.sklearn.log_model(model_rf, "model")

    print(f"Random Forest     — RMSE: {rmse:.2f}  R²: {r2:.4f}")
    print(f"Run ID: {mlflow.active_run().info.run_id}")

# ── DATA DRIFT DETECTION ──────────────────────────────────────────────────────
# Simulates checking if production data has drifted from training data

print("\n=== DATA DRIFT DETECTION ===")

# Simulate production data with drift — income distribution has shifted
df_production = pd.DataFrame(
    {
        "age": np.random.randint(18, 70, 200),
        "income": np.random.randint(60000, 150000, 200),  # shifted higher
        "purchase_history": np.random.randint(1, 50, 200),
        "days_since_last": np.random.randint(1, 365, 200),
    }
)


def detect_drift(reference_df, production_df, features, threshold=0.05):
    """
    KS test compares distributions of reference vs production data.
    p-value below threshold means drift detected.
    """
    print(f"\n{'Feature':<20} {'KS Stat':>10} {'P-Value':>10} {'Drift':>10}")
    print("-" * 55)
    for feature in features:
        stat, p_value = ks_2samp(
            reference_df[feature].values, production_df[feature].values
        )
        drift = p_value < threshold
        status = "🚨 DRIFT" if drift else "✅ OK"
        print(f"{feature:<20} {stat:>10.4f} {p_value:>10.4f} {status:>10}")


detect_drift(X_train, df_production, features)

# ── MODEL PERFORMANCE MONITORING ─────────────────────────────────────────────

print("\n=== PERFORMANCE MONITORING ===")

# Simulate production data WITH labels (e.g. after 30 days of actuals)
df_prod_labeled = df_production.copy()
df_prod_labeled["spend_amount"] = (
    df_prod_labeled["income"] * 0.02
    + df_prod_labeled["purchase_history"] * 30
    - df_prod_labeled["days_since_last"] * 2
    + np.random.normal(0, 200, 200)
).clip(50, 10000)

X_prod = df_prod_labeled[features]
y_prod = df_prod_labeled["spend_amount"]

y_pred_prod = model_rf.predict(X_prod)
prod_r2 = r2_score(y_prod, y_pred_prod)
prod_rmse = np.sqrt(mean_squared_error(y_prod, y_pred_prod))

performance_threshold = 0.75

print(f"Production R²:   {prod_r2:.4f}")
print(f"Production RMSE: {prod_rmse:.2f}")

if prod_r2 < performance_threshold:
    print("🚨 ALERT: Model performance below threshold — retraining required!")
else:
    print("✅ Model performance acceptable — no retraining needed")

# ── VIEW MLFLOW UI ────────────────────────────────────────────────────────────

print("\n=== HOW TO VIEW MLFLOW UI ===")
print("Run this command in your terminal:")
print("  mlflow ui")
print("Then open: http://127.0.0.1:5000")
print("You will see all runs, metrics, and models logged above.")
print("\n✅ MLflow demo complete!")
