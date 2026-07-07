import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("/home/claude/steel_mech_props/data/steel_mech_props.csv")
df.columns = [c.strip() for c in df.columns]
df["Alloy code"] = df["Alloy code"].str.strip()

# Drop one clear data-entry error: Tensile Strength recorded as 6661 MPa
# (next highest value is 830 MPa; physically implausible for low-alloy steel)
df = df[df["Tensile Strength (MPa)"] < 2000].reset_index(drop=True)

print("Shape:", df.shape)

print("Unique alloys:", df["Alloy code"].nunique())
print("Rows per alloy (temp sweeps):")
print(df.groupby("Alloy code").size().describe())

targets = ["0.2% Proof Stress (MPa)", "Tensile Strength (MPa)", "Elongation (%)", "Reduction in Area (%)"]
features = ["C","Si","Mn","P","S","Ni","Cr","Mo","Cu","V","Al","N","Ceq","Nb + Ta","Temperature (°C)"]

print("\nFeature ranges:")
print(df[features].describe().T[["min","max","mean","std"]])

print("\nTarget ranges:")
print(df[targets].describe().T[["min","max","mean","std"]])

# Correlation heatmap
corr = df[features + targets].corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True, linewidths=0.3)
plt.title("Feature-Target Correlation Matrix")
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/correlation_heatmap.png", dpi=150)
plt.close()

# Target distributions
fig, axes = plt.subplots(2,2, figsize=(11,8))
for ax, t in zip(axes.flat, targets):
    ax.hist(df[t], bins=30, color="#4C72B0", edgecolor="white")
    ax.set_title(t)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/target_distributions.png", dpi=150)
plt.close()

# Temperature vs targets (key physical relationship)
fig, axes = plt.subplots(2,2, figsize=(11,8))
for ax, t in zip(axes.flat, targets):
    ax.scatter(df["Temperature (°C)"], df[t], s=8, alpha=0.4)
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel(t)
plt.tight_layout()
plt.savefig("/home/claude/steel_mech_props/plots/temperature_vs_targets.png", dpi=150)
plt.close()

df.to_csv("/home/claude/steel_mech_props/data/steel_mech_props_clean.csv", index=False)
print("\nEDA plots saved. Cleaned data saved (n=%d)." % len(df))

