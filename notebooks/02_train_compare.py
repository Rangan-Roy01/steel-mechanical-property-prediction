"""
Multi-output regression: predict 4 mechanical properties of low-alloy steels
from composition + test temperature.

Key methodological choice: rows are grouped by Alloy code (each alloy tested
at ~9-10 temperatures). A naive random train/test split would leak alloy
composition between train and test (same alloy at different temps in both
sets), inflating scores. We use GroupShuffleSplit / GroupKFold on Alloy code
throughout so the model is genuinely tested on unseen alloy compositions.
"""
import pandas as pd
import numpy as np
import json
import time
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
import joblib

np.random.seed(42)

df = pd.read_csv("/home/claude/steel_mech_props/data/steel_mech_props_clean.csv")

FEATURES = ["C","Si","Mn","P","S","Ni","Cr","Mo","Cu","V","Al","N","Ceq","Nb + Ta","Temperature (°C)"]
TARGETS = ["0.2% Proof Stress (MPa)", "Tensile Strength (MPa)", "Elongation (%)", "Reduction in Area (%)"]
GROUP_COL = "Alloy code"

X = df[FEATURES].values
y = df[TARGETS].values
groups = df[GROUP_COL].values

# Held-out test set: whole alloys never seen during training/tuning
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train = groups[train_idx]

print(f"Train: {len(train_idx)} rows / {len(set(groups_train))} alloys")
print(f"Test:  {len(test_idx)} rows / {len(set(groups[test_idx]))} alloys")

gkf = GroupKFold(n_splits=5)

results = {}
best_estimators = {}

# ---------------------------------------------------------------
# 1. Random Forest (native multi-output support)
# ---------------------------------------------------------------
rf_param_dist = {
    "n_estimators": [200, 300, 500, 800],
    "max_depth": [None, 8, 12, 16, 24],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", 0.5, 0.7, 1.0],
}
rf = RandomForestRegressor(random_state=42, n_jobs=-1)
rf_search = RandomizedSearchCV(
    rf, rf_param_dist, n_iter=25, cv=gkf, scoring="r2",
    n_jobs=-1, random_state=42, refit=True,
)
t0 = time.time()
rf_search.fit(X_train, y_train, groups=groups_train)
print(f"RF tuning done in {time.time()-t0:.1f}s, best CV R2 (avg across targets): {rf_search.best_score_:.4f}")
best_estimators["RandomForest"] = rf_search.best_estimator_

# ---------------------------------------------------------------
# 2. XGBoost (wrapped for multi-output; tune per-target-averaged score)
# ---------------------------------------------------------------
xgb_param_dist = {
    "estimator__n_estimators": [200, 300, 500],
    "estimator__max_depth": [3, 4, 5, 6],
    "estimator__learning_rate": [0.03, 0.05, 0.1, 0.15],
    "estimator__subsample": [0.7, 0.85, 1.0],
    "estimator__colsample_bytree": [0.7, 0.85, 1.0],
    "estimator__min_child_weight": [1, 3, 5],
}
xgb_base = MultiOutputRegressor(XGBRegressor(random_state=42, n_jobs=-1, tree_method="hist"))
xgb_search = RandomizedSearchCV(
    xgb_base, xgb_param_dist, n_iter=25, cv=gkf, scoring="r2",
    n_jobs=-1, random_state=42, refit=True,
)
t0 = time.time()
xgb_search.fit(X_train, y_train, groups=groups_train)
print(f"XGB tuning done in {time.time()-t0:.1f}s, best CV R2 (avg across targets): {xgb_search.best_score_:.4f}")
best_estimators["XGBoost"] = xgb_search.best_estimator_

# ---------------------------------------------------------------
# 3. HistGradientBoosting (wrapped for multi-output)
# ---------------------------------------------------------------
hgb_param_dist = {
    "estimator__max_iter": [150, 250, 400],
    "estimator__max_depth": [None, 4, 6, 8],
    "estimator__learning_rate": [0.03, 0.05, 0.1, 0.15],
    "estimator__l2_regularization": [0.0, 0.1, 0.5, 1.0],
    "estimator__max_leaf_nodes": [15, 31, 63],
}
hgb_base = MultiOutputRegressor(HistGradientBoostingRegressor(random_state=42))
hgb_search = RandomizedSearchCV(
    hgb_base, hgb_param_dist, n_iter=25, cv=gkf, scoring="r2",
    n_jobs=-1, random_state=42, refit=True,
)
t0 = time.time()
hgb_search.fit(X_train, y_train, groups=groups_train)
print(f"HGB tuning done in {time.time()-t0:.1f}s, best CV R2 (avg across targets): {hgb_search.best_score_:.4f}")
best_estimators["HistGradientBoosting"] = hgb_search.best_estimator_

# ---------------------------------------------------------------
# Evaluate all tuned models on the held-out test set, per target
# ---------------------------------------------------------------
metrics_table = {}
for name, model in best_estimators.items():
    preds = model.predict(X_test)
    metrics_table[name] = {}
    for i, t in enumerate(TARGETS):
        r2 = r2_score(y_test[:, i], preds[:, i])
        mae = mean_absolute_error(y_test[:, i], preds[:, i])
        rmse = np.sqrt(mean_squared_error(y_test[:, i], preds[:, i]))
        metrics_table[name][t] = {"R2": round(r2, 4), "MAE": round(mae, 2), "RMSE": round(rmse, 2)}

print("\n=== Test-set performance (held-out alloys) ===")
for name, tdict in metrics_table.items():
    print(f"\n{name}:")
    for t, m in tdict.items():
        print(f"  {t:30s} R2={m['R2']:.3f}  MAE={m['MAE']:.2f}  RMSE={m['RMSE']:.2f}")

with open("/home/claude/steel_mech_props/models/model_comparison_metrics.json", "w") as f:
    json.dump(metrics_table, f, indent=2)

# Pick best model by mean R2 across targets
mean_r2 = {name: np.mean([m["R2"] for m in tdict.values()]) for name, tdict in metrics_table.items()}
best_name = max(mean_r2, key=mean_r2.get)
print(f"\nBest model overall: {best_name} (mean test R2 = {mean_r2[best_name]:.4f})")
print("Mean R2 by model:", {k: round(v,4) for k,v in mean_r2.items()})

best_model = best_estimators[best_name]
joblib.dump(best_model, "/home/claude/steel_mech_props/models/best_model.pkl")
joblib.dump(best_estimators, "/home/claude/steel_mech_props/models/all_tuned_models.pkl")

with open("/home/claude/steel_mech_props/models/best_model_name.json", "w") as f:
    json.dump({"best_model": best_name, "mean_test_r2": mean_r2}, f, indent=2)

# Save train/test split indices & feature list for downstream scripts (SHAP, plots)
np.savez("/home/claude/steel_mech_props/models/split_data.npz",
         X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)
with open("/home/claude/steel_mech_props/models/feature_target_names.json", "w") as f:
    json.dump({"features": FEATURES, "targets": TARGETS}, f, indent=2)

print("\nSaved best model, all tuned models, metrics, and split data.")
