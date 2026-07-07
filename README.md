# Mechanical Property Prediction of Low-Alloy Steels

Multi-output regression model predicting four mechanical properties — 0.2% Proof
Stress, Tensile Strength, Elongation, and Reduction in Area — from chemical
composition and test temperature, using the MatNavi (NIMS) low-alloy steel
dataset (95 alloy compositions, 914 valid test records after cleaning, each
alloy measured across ~9-10 temperatures from 27°C to 650°C).

## Problem framing

Given 15 inputs (13 alloying elements, carbon equivalent `Ceq`, and test
temperature), predict 4 mechanical properties simultaneously. This mirrors a
real process-metallurgy question: estimating how a candidate chemistry and
service temperature will affect strength and ductility before running a
physical tensile test.

## Data cleaning

One row had a Tensile Strength value of 6661 MPa — physically impossible for
low-alloy steel (typical range ~150–1000 MPa; the next-highest value in the
dataset was 830 MPa). This was identified as a data-entry error and dropped
(914 of 915 rows retained).

## Methodology

**Leakage-safe validation.** Each of the 95 alloys appears ~9-10 times (once
per test temperature). A naive random train/test split would put the same
alloy's composition in both sets, letting the model "memorize" alloys rather
than generalize to new chemistries. All splitting and cross-validation was
done with `GroupShuffleSplit` / `GroupKFold` grouped on `Alloy code`, so the
held-out test set contains **19 alloys never seen during training or
hyperparameter tuning**.

**Model comparison.** Three multi-output regressors were tuned via
`RandomizedSearchCV` (25 iterations, 5-fold grouped CV) and compared on the
held-out set:

| Model | Mean Test R² (across 4 targets) |
|---|---|
| **Random Forest** | **0.894** |
| XGBoost | 0.881 |
| HistGradientBoosting | 0.881 |

**Per-target performance (Random Forest, best model):**

| Target | R² | MAE | RMSE |
|---|---|---|---|
| 0.2% Proof Stress (MPa) | 0.937 | 21.6 | 33.3 |
| Tensile Strength (MPa) | 0.938 | 22.3 | 31.0 |
| Elongation (%) | 0.849 | 2.2 | 3.2 |
| Reduction in Area (%) | 0.854 | 3.4 | 4.4 |

**Explainability.** SHAP (TreeExplainer) was used to interpret predictions
globally and per-target. Test temperature was the single strongest driver
across all four properties, followed by vanadium and molybdenum content —
consistent with known secondary-hardening and solid-solution strengthening
mechanisms in low-alloy steels.

## Repository structure
```
steel_mech_props/
├── data/
│   ├── steel_mech_props.csv          # original MatNavi data
│   └── steel_mech_props_clean.csv    # after outlier removal
├── notebooks/
│   ├── 01_eda.py                     # cleaning, correlation analysis
│   ├── 02_train_compare.py           # grouped CV, tuning, model comparison
│   └── 03_shap_plots.py              # evaluation plots + SHAP explainability
├── models/
│   ├── best_model.pkl                # tuned Random Forest (final)
│   ├── all_tuned_models.pkl          # all 3 tuned models
│   └── model_comparison_metrics.json
├── plots/
│   ├── correlation_heatmap.png
│   ├── target_distributions.png
│   ├── temperature_vs_targets.png
│   ├── model_comparison.png
│   ├── predicted_vs_actual.png
│   ├── residuals.png
│   ├── shap_summary_all_targets.png
│   └── global_feature_importance.png
└── requirements.txt
```

## Key finding

Temperature dominates all four properties (expected — strength drops and
ductility rises with temperature in this range), but among alloying elements,
**V and Mo show the highest SHAP impact**, aligning with their role in
secondary carbide/nitride precipitation strengthening — a physically
sensible result rather than a black-box artifact.

---

## CV bullet points (CDC format)

**Mechanical Property Prediction for Low-Alloy Steels | Multi-output Regression, SHAP**
- Built a multi-output regression pipeline predicting 4 mechanical properties (proof stress, tensile strength, elongation, reduction in area) of low-alloy steels from 15 composition/temperature features on 914 real NIMS MatNavi test records spanning 95 alloys.
- Designed leakage-safe grouped cross-validation (GroupKFold/GroupShuffleSplit by alloy) to ensure model generalizes to **unseen alloy chemistries**, not just unseen test points, closing a common data-leakage gap in materials ML.
- Benchmarked Random Forest, XGBoost, and HistGradientBoosting with RandomizedSearchCV (25-iteration grouped 5-fold tuning); selected Random Forest as best performer, achieving **R² of 0.94 (proof stress), 0.94 (tensile strength), 0.85 (elongation), 0.85 (reduction in area)** on held-out alloys.
- Applied SHAP (TreeExplainer) to interpret predictions across all 4 targets, identifying temperature, V, and Mo as dominant drivers — consistent with known secondary-hardening metallurgy, strengthening the model's physical credibility for recruiters/panels.
- Identified and corrected a physically implausible outlier (6661 MPa tensile strength entry) via domain-knowledge-driven data validation before training.

*(Trim to 2-3 bullets on the CV itself; keep the rest for interview talking points.)*
