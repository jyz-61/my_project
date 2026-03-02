import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

# ── GENERATE SAMPLE DATA ──────────────────────────────────────────────────────
# Simulates customer spend prediction dataset

np.random.seed(42)
n = 1000

df = pd.DataFrame(
    {
        "age": np.random.randint(18, 70, n),
        "income": np.random.randint(20000, 120000, n),
        "purchase_history": np.random.randint(1, 50, n),
        "days_since_last": np.random.randint(1, 365, n),
        "spend_amount": np.random.randint(50, 5000, n),
    }
)

# Add realistic relationship — higher income + purchase history = higher spend
df["spend_amount"] = (
    df["income"] * 0.02
    + df["purchase_history"] * 30
    - df["days_since_last"] * 2
    + np.random.normal(0, 200, n)
).clip(50, 10000)

print("Dataset shape:", df.shape)
print(df.describe())

# ── FEATURES AND TARGET ───────────────────────────────────────────────────────

features = ["age", "income", "purchase_history", "days_since_last"]
target = "spend_amount"

X = df[features]
y = df[target]

# ── TRAIN / VALIDATION / TEST SPLIT ──────────────────────────────────────────
# 60% train, 20% validation, 20% test

X_trainval, X_test, y_trainval, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
X_train, X_val, y_train, y_val = train_test_split(
    X_trainval, y_trainval, test_size=0.25, random_state=42
)

print(f"\nTrain size:      {len(X_train)}")
print(f"Validation size: {len(X_val)}")
print(f"Test size:       {len(X_test)}")

# ── SCALE FEATURES ────────────────────────────────────────────────────────────
# Required for Linear, Ridge, Lasso — not for tree models

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # fit ONLY on train
X_val_scaled = scaler.transform(X_val)  # transform only
X_test_scaled = scaler.transform(X_test)  # transform only

# ── TRAIN AND COMPARE MULTIPLE MODELS ────────────────────────────────────────

models = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "Lasso": Lasso(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

print("\n=== VALIDATION SET RESULTS ===")
val_results = {}

for name, model in models.items():
    # Tree models use unscaled data, linear models use scaled
    if name in ["Linear Regression", "Ridge", "Lasso"]:
        model.fit(X_train_scaled, y_train)
        y_pred_val = model.predict(X_val_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred_val = model.predict(X_val)

    rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
    mae = mean_absolute_error(y_val, y_pred_val)
    r2 = r2_score(y_val, y_pred_val)

    val_results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    print(f"{name:25} RMSE: {rmse:8.2f}  MAE: {mae:8.2f}  R²: {r2:.4f}")

# ── PICK BEST MODEL ───────────────────────────────────────────────────────────

best_name = min(val_results, key=lambda x: val_results[x]["RMSE"])
print(f"\nBest model on validation set: {best_name}")

# ── HYPERPARAMETER TUNING ON BEST MODEL ──────────────────────────────────────

print("\n=== HYPERPARAMETER TUNING (GridSearchCV) ===")

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 5],
}

grid_search = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    verbose=1,
)
grid_search.fit(X_train, y_train)

print(f"Best params: {grid_search.best_params_}")
print(f"Best CV RMSE: {-grid_search.best_score_:.2f}")

# ── FINAL EVALUATION ON TEST SET ─────────────────────────────────────────────
# Only done ONCE at the very end — never tune based on test results

best_model = grid_search.best_estimator_
y_pred_test = best_model.predict(X_test)

rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
mae_test = mean_absolute_error(y_test, y_pred_test)
r2_test = r2_score(y_test, y_pred_test)

print("\n=== FINAL TEST SET EVALUATION ===")
print(f"RMSE: {rmse_test:.2f}")
print(f"MAE:  {mae_test:.2f}")
print(f"R²:   {r2_test:.4f}")

# ── FEATURE IMPORTANCE ────────────────────────────────────────────────────────

importances = pd.DataFrame(
    {
        "feature": features,
        "importance": best_model.feature_importances_,
    }
).sort_values("importance", ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(importances.to_string(index=False))

# ── CROSS VALIDATION ─────────────────────────────────────────────────────────

cv_scores = cross_val_score(
    RandomForestRegressor(**grid_search.best_params_, random_state=42),
    X_train,
    y_train,
    cv=5,
    scoring="r2",
)
print(f"\nCross-validation R² scores: {cv_scores.round(4)}")
print(f"Mean R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# ── PLOT ACTUAL VS PREDICTED ──────────────────────────────────────────────────

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred_test, alpha=0.5, color="steelblue")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", lw=2)
plt.xlabel("Actual Spend")
plt.ylabel("Predicted Spend")
plt.title("Actual vs Predicted — Random Forest")
plt.tight_layout()
plt.savefig("reports/actual_vs_predicted.png")
print("\n✅ Plot saved to reports/actual_vs_predicted.png")
print("✅ Regression complete!")
