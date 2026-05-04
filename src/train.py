"""
Gold Rate vs USD/INR — Linear Regression
-----------------------------------------
Predicts the Indian gold rate (₹/10g) from the USD/INR exchange rate
using Linear Regression with hyperparameter search.

"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Paths

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH   = os.path.join(BASE_DIR, "data", "Gold vs USDINR.csv")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
 
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# 1. Load & clean data

data = pd.read_csv(DATA_PATH)

# Remove ₹ symbol and commas, then convert to float
data["Goldrate"] = (
    data["Goldrate"]
    .replace(r"₹", "", regex=True)
    .replace(r",",  "", regex=True)
    .astype(float)
)

print("Dataset shape:", data.shape)
print(data.head())
print("\nMissing values:\n", data.isnull().sum())


# 2. Features and target 

X = data[["USD_INR"]]      # 2D DataFrame — required by sklearn
y = data["Goldrate"]       # 1D Series is fine for regression


# 3. Train / test split 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.1, random_state=42
)


# 4. Feature scaling

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit only on train
X_test_scaled  = scaler.transform(X_test)         # apply same params to test


# 5. Baseline LinearRegression 

model = LinearRegression()
model.fit(X_train_scaled, y_train)

print(f"\nCoefficient  : {model.coef_[0]:.4f}")
print(f"Intercept    : {model.intercept_:.4f}")


# 6. Evaluate on test set

y_pred_test  = model.predict(X_test_scaled)
y_pred_train = model.predict(X_train_scaled)

mse  = mean_squared_error(y_test, y_pred_test)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred_test)
r2   = r2_score(y_test, y_pred_test)

print("\n── Test set metrics ──────────────────")
print(f"  MSE  : {mse:,.2f}")
print(f"  RMSE : {rmse:,.2f}")
print(f"  MAE  : {mae:,.2f}")
print(f"  R²   : {r2:.4f}")


# 7. Hyperparameter search & Best model train
# Note: LinearRegression has very few tunable params.
# RandomizedSearchCV is used here for learning purposes;
# in practice GridSearchCV would cover all combinations in one run.

param_grid = {
    "copy_X":       [True, False],
    "fit_intercept":[True, False],
    "positive":     [True, False],
}

search = RandomizedSearchCV(
    LinearRegression(),
    param_grid,
    n_iter=8,        # all combinations = 2×2×2 = 8
    cv=5,
    scoring="r2",
    random_state=42,
    n_jobs=-1,
)
# Note: search on unscaled X so params are found independently of the scaler
search.fit(X_train, y_train)

print("\n── Best hyperparameters ──────────────")
print(" ", search.best_params_)


best_model = search.best_estimator_ 

best_model.fit(X_train_scaled, y_train)

y_best_pred_test  = best_model.predict(X_test_scaled)
y_best_pred_train = best_model.predict(X_train_scaled)

mse  = mean_squared_error(y_test, y_best_pred_test)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_best_pred_test)
r2   = r2_score(y_test, y_best_pred_test)

print("\n── Test set metrics for best_model ──────────────────")
print(f"  MSE  : {mse:,.2f}")
print(f"  RMSE : {rmse:,.2f}")
print(f"  MAE  : {mae:,.2f}")
print(f"  R²   : {r2:.4f}")

# 8. Save model & scaler

model_path  = os.path.join(MODELS_DIR, "regression.pkl")
scaler_path = os.path.join(MODELS_DIR, "scaler.pkl")
 
with open(model_path, "wb") as f:
    pickle.dump(model, f)
 
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
 
print(f"\n── Saved models ──────────────────────")
print(f"  Model  → {model_path}")
print(f"  Scaler → {scaler_path}")

# 9. Visualise results 

def _plot(x_raw, y_true, y_pred, title, filename):
    """Scatter of actuals + regression line."""
    sort_idx = x_raw.squeeze().argsort()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x_raw, y_true, alpha=0.5, s=20, label="Actual", color="#1f77b4")
    ax.plot(
        x_raw.squeeze().values[sort_idx],
        y_pred[sort_idx],
        color="tomato", linewidth=2, label="Predicted",
    )
    ax.set_xlabel("USD / INR")
    ax.set_ylabel("Gold Rate (₹)")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved → {path}")
 
print("\n── Saving plots ──────────────────────")
_plot(X_train, y_train, y_pred_train, "Train set — fit", "train_fit.png")
_plot(X_test,  y_test,  y_pred_test,  "Test set — fit",  "test_fit.png")


# 10. Verify pickled model loads correctly 

try:
    with open(model_path, "rb") as f:
        loaded_model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        loaded_scaler = pickle.load(f)
    
    sample = loaded_scaler.transform([[83.0]])
    pred   = loaded_model.predict(sample)
    print(f"\n── Pickle verification ───────────────")
    print(f"  Model and scaler loaded successfully")
    print(f"  Sample prediction (USD/INR=83): ₹{pred[0]:,.0f}")
except Exception as e:
    print(f"  Pickle load failed: {e}")

print("\nDone.")