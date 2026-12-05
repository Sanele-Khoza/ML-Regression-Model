#load the toolkit for command lines, folders and files
import argparse
import os
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

#MAKE THE SHARED PROJECT MODULES IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import read_dataset

#WHERE AM I
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "crop_yield_data_mean_15col.csv")

#THE 5 WORD-VALUED INPUTS, WHICH GET ONE-HOT ENCODED
user_cols = ["crop_type", "irrigation_method", "soil_type",
             "seed_quality", "fertilized"]

#THE 9 NUMERIC MEASUREMENTS
env_cols = ["soil_ph", "irrigation_mm", "nitrogen_kg_ha", "rainfall_mm",
            "avg_temp_c", "phosphorus_kg_ha", "humidity_pct",
            "pest_index", "potassium_kg_ha"]

#THE COLUMN BEING PREDICTED
target = "crop_yield_tons"

#ONE SEED KEEPS THE SPLIT, THE FOLDS AND THE ESTIMATOR REPRODUCIBLE
RANDOM_STATE = 42

#COMMAND-LINE OPTIONS, PARSED AT IMPORT TIME
ap = argparse.ArgumentParser(description="Compare feature sets")
ap.add_argument("dataset", nargs="?", default=None)
ap.add_argument("--folds", type=int, default=0,
                help="also cross-validate with this many folds (0 = off)")
ap.add_argument("--quick", action="store_true",
                help="subsample the training portion to 20k rows")
ARGS = ap.parse_args()

#THE FEATURE GROUPS: user_cols = THE 5 A FARMER KNOWS,
#env_cols = THE 9 MEASUREMENTS HE OR SHE USUALLY CANNOT SUPPLY

DATA_ARG = ARGS.dataset or DATA

df = read_dataset(DATA_ARG)
print("Dataset: %s | %d rows" % (os.path.basename(DATA_ARG), len(df)))

#SEPARATE THE OUTCOME (y) FROM THE INPUTS (X)
y = df[target]
X_all = df.drop(columns=[target])

#ONE SHARED SPLIT SO ALL THREE MODELS SCORE THE SAME ROWS
X_tr, X_te, y_tr, y_te = train_test_split(X_all, y, test_size=0.2,
                                          random_state=RANDOM_STATE,
                                          stratify=df["crop_type"])
print("Train: %d | Test: %d" % (len(X_tr), len(X_te)))

#THE CROSS-VALIDATION BLOCK RUNS ON THE TRAINING PORTION ONLY
X_cv, y_cv = X_tr, y_tr
if ARGS.quick:
    #A SEEDED GENERATOR SO --quick STAYS REPRODUCIBLE
    import numpy as np
    rng = np.random.default_rng(RANDOM_STATE)
    keep = rng.choice(len(X_cv), size=min(20000, len(X_cv)), replace=False)
    X_cv, y_cv = X_cv.iloc[keep], y_cv.iloc[keep]
    print("CV mode  : --quick, %d-row subsample of the training portion"
          % len(X_cv))

#ONLY THE COLUMNS THIS DATASET ACTUALLY HAS
categorical = [c for c in X_all.columns
               if not pd.api.types.is_numeric_dtype(X_all[c])]
print("Categorical: %s" % categorical)


#BUILD A LINEAR-REGRESSION PIPELINE FOR ONE FEATURE SET
def make_pipe(features):
    #KEEP THE GENUINELY CATEGORICAL COLUMNS, TREAT THE REST AS NUMERIC
    cats = [f for f in features if f in categorical]
    nums = [f for f in features if f not in categorical]

    ct = ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="ignore"), cats),
        ("num", "passthrough", nums),
    ])
    #THE SAME ALGORITHM FOR ALL THREE SETS ISOLATES THE EFFECT OF THE INPUTS
    return Pipeline([("prep", ct), ("model", LinearRegression())])


#FIT ONE FEATURE SET ON THE SHARED SPLIT AND SCORE THE TEST SPLIT
def evaluate(name, features, X_train, X_test):
    pipe = make_pipe(features)
    pipe.fit(X_train, y_tr)
    pred = pipe.predict(X_test)

    r2 = r2_score(y_te, pred)
    rmse = root_mean_squared_error(y_te, pred)
    mae = mean_absolute_error(y_te, pred)

    n_num = len([f for f in features if f not in categorical])

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)
    #A SCORE WITHOUT ITS INPUTS IS NOT EVIDENCE
    print("Features  : %d (%d numeric, %d categorical)"
          % (len(features), n_num, len(features) - n_num))
    print("           %s" % ", ".join(features))
    print("R-squared : %.4f" % r2)
    print("RMSE      : %.4f" % rmse)
    print("MAE       : %.4f" % mae)
    return {"name": name, "r2": r2, "rmse": rmse, "mae": mae}


#K-FOLD CV OF ONE FEATURE SET ON THE TRAINING PORTION
def evaluate_cv(name, features):
    pipe = make_pipe(features)

    #shuffle=True STOPS THE ROW ORDER OF THE FILE CREATING THE FOLDS
    kf = KFold(n_splits=ARGS.folds, shuffle=True, random_state=RANDOM_STATE)

    #SKLEARN MAXIMISES, SO THE ERROR SCORERS COME BACK NEGATIVE
    res = cross_validate(pipe, X_cv[features], y_cv, cv=kf, scoring={
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
    }, n_jobs=1)

    out = {"name": name,
           "cv_r2": float(res["test_r2"].mean()),
           "cv_r2_sd": float(res["test_r2"].std()),
           "cv_rmse": float(-res["test_rmse"].mean()),
           "cv_rmse_sd": float(res["test_rmse"].std())}

    print("\n" + "=" * 60)
    print("%s  [%d-fold CV on the training portion]" % (name, ARGS.folds))
    print("=" * 60)
    #THE +/- FIGURE IS THE SPREAD ACROSS FOLDS
    print("CV R2     : %.4f +/- %.4f" % (out["cv_r2"], out["cv_r2_sd"]))
    print("CV RMSE   : %.4f +/- %.4f" % (out["cv_rmse"], out["cv_rmse_sd"]))
    print("per-fold  : %s" % [round(float(v), 4) for v in res["test_r2"]])
    return out


#FILL MISSING ENVIRONMENTAL VALUES WITH THE MEDIAN FOR THAT ROW'S CROP
def impute_frame(frame):
    out = frame.copy()
    for crop in out["crop_type"].unique():
        mask = out["crop_type"] == crop
        for c in env_cols:
            out.loc[mask, c] = out.loc[mask, c].fillna(medians.loc[crop, c])
    return out


#MODEL A: EVERY AVAILABLE INPUT
results = []
results.append(evaluate("MODEL A: All features", X_all.columns.tolist(),
                        X_tr, X_te))

#MODEL B: ONLY WHAT A FARMER ACTUALLY KNOWS
results.append(evaluate("MODEL B: User-provided features only", user_cols,
                        X_tr[user_cols], X_te[user_cols]))

#MODEL C: USER INPUTS PLUS VALUES ESTIMATED FROM PER-CROP MEDIANS
medians = df.groupby("crop_type")[env_cols].median()

X_tr_imp = impute_frame(X_tr.reset_index(drop=True)).copy()
X_te_imp = impute_frame(X_te.reset_index(drop=True)).copy()
results.append(evaluate("MODEL C: User features + estimated env (crop-group medians)",
                        user_cols + env_cols,
                        X_tr_imp[user_cols + env_cols],
                        X_te_imp[user_cols + env_cols]))

print("\n" + "=" * 60)
print("COMPARISON SUMMARY")
print("=" * 60)
compare = pd.DataFrame(results)
print(compare.to_string(index=False))

#EACH RESULT AS A PERCENTAGE CHANGE FROM THE USER-ONLY MODEL
baseline = results[1]["r2"]
for r in results:
    delta = (r["r2"] - baseline) / baseline * 100
    print("%s: R2=%.4f vs user-only baseline %+.1f%%"
          % (r["name"], r["r2"], delta))

if ARGS.folds:
    cv_results = [
        evaluate_cv("MODEL A: All features", X_all.columns.tolist()),
        evaluate_cv("MODEL B: User-provided features only", user_cols),
        evaluate_cv("MODEL C: User features + estimated env (crop-group medians)",
                    user_cols + env_cols),
    ]

    print("\n" + "=" * 60)
    print("CROSS-VALIDATION SUMMARY (%d-fold)" % ARGS.folds)
    print("=" * 60)
    cv_table = pd.DataFrame([
        {k: (round(v, 4) if isinstance(v, float) else v)
         for k, v in r.items()} for r in cv_results])
    print(cv_table.to_string(index=False))

    #RANK ON CV RMSE, THE SAME METRIC THE ALGORITHM SELECTION USES
    best = min(cv_results, key=lambda d: d["cv_rmse"])
    print("\nBest on CV RMSE: %s" % best["name"])

    #A WIDE FOLD SPREAD MEANS THE CLOSE CALLS MEAN LITTLE
    widest = max(cv_results, key=lambda d: d["cv_r2_sd"])
    if widest["cv_r2_sd"] > 0.01:
        print("NOTE: %s varies by %.4f across folds, so treat close "
              "comparisons with care." % (widest["name"], widest["cv_r2_sd"]))
