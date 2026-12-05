#REGRESSION PLOTS FOR THE CROP-YIELD MODEL
#RUN:  python model/make_plots.py [dataset.csv]
#OUTPUT: plots/*.png  (7 figures, selected by the user)

import os
import sys

import matplotlib
matplotlib.use("Agg")          #HEADLESS: SAVE FILES, DO NOT OPEN WINDOWS
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import (cross_validate, learning_curve,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import read_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = sys.argv[1] if len(sys.argv) > 1 else "crop_yield_data_mean_15col.csv"
OUTDIR = os.path.join(ROOT, "plots")
os.makedirs(OUTDIR, exist_ok=True)

TARGET = "crop_yield_tons"
CATEGORICALS = ["crop_type", "irrigation_method", "soil_type",
                "seed_quality", "fertilized"]
ENVIRONMENTAL = ["soil_ph", "irrigation_mm", "nitrogen_kg_ha", "rainfall_mm",
                 "avg_temp_c", "phosphorus_kg_ha", "humidity_pct",
                 "pest_index", "potassium_kg_ha"]
FEATURES = CATEGORICALS + ENVIRONMENTAL
RANDOM_STATE = 42

df = read_dataset(DATA)
print("Dataset: %s | %d rows" % (os.path.basename(DATA), len(df)))

y = df[TARGET]
X = df[FEATURES]

X_dev, X_test, y_dev, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE,
    stratify=df["crop_type"])
print("Split  : %d train / %d test" % (len(X_dev), len(X_test)))


def build_pipeline(kind):
    prep = ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="ignore"), CATEGORICALS),
        ("num", "passthrough", ENVIRONMENTAL),
    ])
    if kind == "hgb":
        model = HistGradientBoostingRegressor(random_state=RANDOM_STATE)
    else:
        model = LinearRegression()
    return Pipeline([("prep", prep), ("model", model)])


#THE DEPLOYED WINNER IS GRADIENT BOOSTING, SO THE DIAGNOSTIC PLOTS USE IT
pipe = build_pipeline("hgb")
pipe.fit(X_dev, y_dev)
pred = pipe.predict(X_test)
resid = y_test - pred

print("Winner model  : Gradient boosting (HistGradientBoosting)")
print("Test R2       : %.4f" % r2_score(y_test, pred))
print("Test RMSE     : %.4f" % np.sqrt(mean_squared_error(y_test, pred)))


def save(fig, name):
    path = os.path.join(OUTDIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved %s" % path)


#1) ACTUAL VS PREDICTED ----------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(y_test, pred, s=6, alpha=0.25, color="steelblue")
lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
ax.plot(lims, lims, "r--", lw=1.2, label="y = x")
ax.set_xlabel("Actual yield (tons/ha)")
ax.set_ylabel("Predicted yield (tons/ha)")
ax.set_title("Actual vs Predicted (test set)\nR2=%.3f" % r2_score(y_test, pred))
ax.legend()
save(fig, "01_actual_vs_predicted.png")

#2) RESIDUALS VS PREDICTED -------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(pred, resid, s=6, alpha=0.25, color="darkorange")
ax.axhline(0, color="red", lw=1.2, ls="--")
ax.set_xlabel("Predicted yield (tons/ha)")
ax.set_ylabel("Residual (actual - predicted)")
ax.set_title("Residuals vs Predicted (test set)")
save(fig, "02_residuals_vs_predicted.png")

#3) RESIDUAL HISTOGRAM -----------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 5))
ax.hist(resid, bins=40, color="steelblue", edgecolor="white")
ax.axvline(0, color="red", lw=1.2, ls="--")
ax.set_xlabel("Residual (actual - predicted)")
ax.set_ylabel("Frequency")
ax.set_title("Residual Distribution (test set)")
save(fig, "03_residual_histogram.png")

#4) FEATURE IMPORTANCE (PERMUTATION, WORKS FOR ANY MODEL) -------------------
#HistGradientBoosting has no feature_importances_ here, so permute each
#variable on a test sub-sample and measure the R2 drop it causes.
from sklearn.inspection import permutation_importance
rng = np.random.default_rng(RANDOM_STATE)
keep = rng.choice(len(X_test), size=min(10000, len(X_test)), replace=False)
perm = permutation_importance(pipe, X_test.iloc[keep], y_test.iloc[keep],
                              scoring="r2", n_repeats=5,
                              random_state=RANDOM_STATE, n_jobs=1)
imp = pd.Series(perm.importances_mean,
                index=FEATURES).sort_values(ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 5))
imp.plot.barh(color="seagreen", ax=ax)
for i, name in enumerate(imp.index.values):
    std = perm.importances_std[FEATURES.index(name)]
    ax.errorbar(x=imp.values[i], y=i, xerr=std, color="black", lw=1)
ax.set_title("Top 10 Permutation Importances (Gradient boosting)")
ax.invert_yaxis()
ax.set_xlabel("R2 drop when the feature is shuffled")
ax.set_ylabel("Feature")
save(fig, "04_feature_importance.png")

#5) CORRELATION HEATMAP ----------------------------------------------------
num = ENVIRONMENTAL + [TARGET]
corr = df[num].corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=90)
ax.set_yticklabels(corr.columns)
for r in range(len(corr)):
    for c in range(len(corr)):
        ax.text(c, r, "%.2f" % corr.iloc[r, c],
                ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlation Matrix (numeric features + target)")
save(fig, "05_correlation_heatmap.png")

#6) YIELD BY CROP BOXPLOT --------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 5.5))
df.boxplot(column=TARGET, by="crop_type", ax=ax, grid=False, rot=30)
ax.set_title("")
ax.set_ylabel("Yield (tons/ha)")
ax.set_xlabel("crop_type")
plt.suptitle("Yield Distribution by Crop")
save(fig, "06_yield_by_crop.png")

#7) LEARNING CURVE ----------------------------------------------------------
#Linear regression is several orders of magnitude faster than the boosting one,
#so the size-vs-score behaviour is shown with it; the conclusion for the dataset
#(a large sample is genuinely useful) is the same for both.
rng = np.random.default_rng(RANDOM_STATE)
keep = rng.choice(len(X_dev), size=min(20000, len(X_dev)), replace=False)
X_lc, y_lc = X_dev.iloc[keep], y_dev.iloc[keep]

lc = build_pipeline("linear")
train_sizes, train_scores, val_scores = learning_curve(
    lc, X_lc, y_lc, cv=5, train_sizes=np.linspace(0.1, 1.0, 6),
    scoring="neg_root_mean_squared_error", n_jobs=1)

train_mean = -train_scores.mean(axis=1)
val_mean = -val_scores.mean(axis=1)
train_std = train_scores.std(axis=1)
val_std = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.plot(train_sizes, train_mean, "o-", color="steelblue", label="Train RMSE")
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std,
                alpha=0.2, color="steelblue")
ax.plot(train_sizes, val_mean, "o-", color="darkorange", label="Validation RMSE")
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std,
                alpha=0.2, color="darkorange")
ax.set_xlabel("Training set size (rows)")
ax.set_ylabel("RMSE (tons/ha)")
ax.set_title("Learning Curve (Linear regression, 5-fold)")
ax.legend()
ax.grid(True, alpha=0.3)
save(fig, "07_learning_curve.png")

print("\nAll 7 plots written to %s" % OUTDIR)