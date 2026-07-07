import numpy as np
import pandas as pd
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

with open("/home/claude/steel_mech_props/models/feature_target_names.json") as f:
    names = json.load(f)
FEATURES, TARGETS = names["features"], names["targets"]

data = np.load("/home/claude/steel_mech_props/models/split_data.npz")
X_train, X_test, y_train, y_test = data["X_train"], data["X_test"], data["y_train"], data["y_test"]

best_model = joblib.load("/home/claude/steel_mech_props/models/best_model.pkl")
with open("/home/claude/steel_mech_props/models/best_model_name.json") as f:
    best_info = json.load(f)
print("Best model:", best_info["best_model"])

preds = best_model.predict(X_test)

# ---------------------------------------------------------------
# Predicted vs Actual (2x2 grid, one per target)
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 10))
for i, (ax, t) in enumerate(zip(axes.flat, TARGETS)):
    ax.scatter(y_test[:, i], preds[:, i], alpha=0.6, s=25, color="#2E5A88", edgecolor="white", linewidth=0.3)
    lims = [min(y_test[:, i].min(), preds[:, i].min()), max(y_test[:, i].max(), preds[:, i].max())]
    ax.plot(lims, lims, "r--", linewidth=1.2, label="Ideal (y=x)")
    ax.set_xlabel(f"Actual {t}")
    ax.set_ylabel(f"Predicted {t}")
    ax.set_title(t)
    ax.legend(fontsize=8)
plt.suptitle(f"Predicted vs Actual — {best_info['best_model']} (held-out alloys)", y=1.01)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/predicted_vs_actual.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# Residual plots
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 10))
for i, (ax, t) in enumerate(zip(axes.flat, TARGETS)):
    residuals = y_test[:, i] - preds[:, i]
    ax.scatter(preds[:, i], residuals, alpha=0.6, s=25, color="#B85450", edgecolor="white", linewidth=0.3)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel(f"Predicted {t}")
    ax.set_ylabel("Residual (Actual - Predicted)")
    ax.set_title(t)
plt.suptitle("Residual Plots (held-out alloys)", y=1.01)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/residuals.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------------------------------------------------------------
# Model comparison bar chart
# ---------------------------------------------------------------
with open("/home/claude/steel_mech_props/models/model_comparison_metrics.json") as f:
    metrics_table = json.load(f)

models_list = list(metrics_table.keys())
x = np.arange(len(TARGETS))
width = 0.25
fig, ax = plt.subplots(figsize=(10, 5.5))
for j, m in enumerate(models_list):
    r2_vals = [metrics_table[m][t]["R2"] for t in TARGETS]
    ax.bar(x + (j - 1) * width, r2_vals, width, label=m)
ax.set_xticks(x)
ax.set_xticklabels([t.replace(" (MPa)", "\n(MPa)").replace(" (%)", "\n(%)") for t in TARGETS], fontsize=9)
ax.set_ylabel("Test R²")
ax.set_title("Model Comparison: Test R² by Target (held-out alloys)")
ax.legend()
ax.set_ylim(0, 1)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/model_comparison.png", dpi=150)
plt.close()

# ---------------------------------------------------------------
# SHAP analysis — RandomForest supports TreeExplainer directly on
# multi-output; produce a summary plot per target
# ---------------------------------------------------------------
print("Computing SHAP values...")
explainer = shap.TreeExplainer(best_model)
shap_values = explainer.shap_values(X_test)  # list of arrays (one per output) for multi-output RF

X_test_df = pd.DataFrame(X_test, columns=FEATURES)

fig, axes = plt.subplots(2, 2, figsize=(13, 11))
for i, (ax, t) in enumerate(zip(axes.flat, TARGETS)):
    plt.sca(ax)
    sv = shap_values[i] if isinstance(shap_values, list) else shap_values[:, :, i]
    shap.summary_plot(sv, X_test_df, show=False, plot_size=None)
    ax.set_title(t, fontsize=11)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/shap_summary_all_targets.png", dpi=150, bbox_inches="tight")
plt.close()

# Global feature importance (mean |SHAP| averaged across all 4 targets)
mean_abs_shap = np.zeros(len(FEATURES))
for i in range(len(TARGETS)):
    sv = shap_values[i] if isinstance(shap_values, list) else shap_values[:, :, i]
    mean_abs_shap += np.abs(sv).mean(axis=0)
mean_abs_shap /= len(TARGETS)

order = np.argsort(mean_abs_shap)[::-1]
plt.figure(figsize=(8, 6))
plt.barh([FEATURES[i] for i in order][::-1], [mean_abs_shap[i] for i in order][::-1], color="#4C72B0")
plt.xlabel("Mean |SHAP value| (averaged across all 4 targets)")
plt.title("Global Feature Importance")
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/global_feature_importance.png", dpi=150)
plt.close()

print("Top 5 features overall:")
for i in order[:5]:
    print(f"  {FEATURES[i]}: {mean_abs_shap[i]:.3f}")

print("\nAll plots saved.")
