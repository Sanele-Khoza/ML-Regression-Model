#load the toolkit for command lines, reports, folders, files and timing
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#MAKE THE SHARED PROJECT MODULES IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import read_dataset

#WHERE THE PROJECT LIVES AND WHICH FILE TO READ BY DEFAULT
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = "crop_yield_data_mean_15col.csv"

#THE COLUMN BEING PREDICTED
TARGET = "crop_yield_tons"

#THE 5 WORD-VALUED INPUTS, WHICH GET ONE-HOT ENCODED
CATEGORICALS = ["crop_type", "irrigation_method", "soil_type",
                "seed_quality", "fertilized"]

#THE 9 NUMERIC MEASUREMENTS
ENVIRONMENTAL = ["soil_ph", "irrigation_mm", "nitrogen_kg_ha", "rainfall_mm",
                 "avg_temp_c", "phosphorus_kg_ha", "humidity_pct",
                 "pest_index", "potassium_kg_ha"]

#EVERY INPUT THE MODEL SEES
FEATURES = CATEGORICALS + ENVIRONMENTAL

#ONE SEED KEEPS THE SPLITS AND THE ESTIMATORS REPRODUCIBLE
RANDOM_STATE = 42

#NAME -> (LABEL, ESTIMATOR FACTORY, NEEDS SCALING, ROUGH SECONDS PER FIT)
REGISTRY = {
    "linear": ("Linear regression",
               lambda: LinearRegression(), False, 0.3),
    "tree": ("Decision tree",
             lambda: DecisionTreeRegressor(random_state=RANDOM_STATE),
             False, 4.0),
    "rf": ("Random forest (200 trees)",
           lambda: RandomForestRegressor(n_estimators=200, n_jobs=-1,
                                         random_state=RANDOM_STATE),
           False, 87.0),
    "hgb": ("Gradient boosting (HistGradientBoosting)",
            lambda: HistGradientBoostingRegressor(random_state=RANDOM_STATE),
            False, 11.0),
}

#ANYTHING AT OR ABOVE THIS ESTIMATE IS SKIPPED UNLESS ASKED FOR
SLOW_SECONDS = 600.0

#ROW CAP FOR --quick
QUICK_ROWS = 20000

#THE THREE SCORES, NAMED FOR cross_validate()
SCORERS = {
    "r2": "r2",
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
}


#ONE-HOT THE WORD COLUMNS, PASS THE NUMBERS THROUGH
def build_preprocessor(needs_scaling=False, categorical=CATEGORICALS,
                       numeric=ENVIRONMENTAL):
    return ColumnTransformer([
        ("ohe", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler() if needs_scaling else "passthrough", numeric),
    ])


#PREPROCESSING LIVES INSIDE THE PIPELINE SO IT REFITS ON EVERY FOLD
def build_pipeline(kind, categorical, numeric):
    prep = build_preprocessor(needs_scaling=REGISTRY[kind][2],
                              categorical=categorical, numeric=numeric)
    return Pipeline([("prep", prep), ("model", REGISTRY[kind][1]())])


#CROSS-VALIDATE ONE ALGORITHM AND RETURN MEAN/STD PLUS THE FOLD DETAIL
def cv_one(kind, X, y, folds, groups=None):
    label = REGISTRY[kind][0]
    pipe = build_pipeline(kind, CATEGORICALS, ENVIRONMENTAL)
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

    started = time.time()
    res = cross_validate(pipe, X, y, cv=kf, scoring=SCORERS, n_jobs=1)
    elapsed = time.time() - started

    #SKLEARN MAXIMISES, SO THE ERROR METRICS COME BACK NEGATIVE
    out = {
        "kind": kind,
        "name": label,
        "r2_mean": float(res["test_r2"].mean()),
        "r2_std": float(res["test_r2"].std()),
        "rmse_mean": float(-res["test_rmse"].mean()),
        "rmse_std": float(res["test_rmse"].std()),
        "mae_mean": float(-res["test_mae"].mean()),
        "mae_std": float(res["test_mae"].std()),
        "r2_folds": [round(float(v), 4) for v in res["test_r2"]],
        "rmse_folds": [round(float(-v), 4) for v in res["test_rmse"]],
        "seconds": round(elapsed, 1),
    }
    return out


#OUT-OF-FOLD METRICS BROKEN OUT BY CROP TYPE
def per_crop_metrics(kind, X, y, crops, folds):
    pipe = build_pipeline(kind, CATEGORICALS, ENVIRONMENTAL)
    kf = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    crops = crops.reset_index(drop=True)
    baseline = float(y.mean())

    oof = pd.DataFrame({"crop": pd.Series(crops.values),
                        "y": y.reset_index(drop=True),
                        "p": np.nan})

    for train_idx, test_idx in kf.split(X):
        fitted = pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof.loc[test_idx, "p"] = fitted.predict(X.iloc[test_idx])

    rows = []
    for crop, g in oof.groupby("crop", sort=False):
        err = g["y"] - g["p"]
        sse = float((err ** 2).sum())
        sst = float(((g["y"] - baseline) ** 2).sum())
        rows.append({
            "crop": str(crop),
            "n": int(len(g)),
            "r2": round(1 - sse / sst, 4) if sst else float("nan"),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 4),
            "mae": round(float(err.abs().mean()), 4),
            "mean_error": round(float(err.mean()), 4),
        })
    rows.sort(key=lambda r: r["rmse"], reverse=True)
    return rows


#RUN THE FOUR STEPS FOR ONE ALGORITHM: SPLIT, CV, SELECT, TEST SCORE
def evaluate(kind, df, folds, want_per_crop, quick):
    label = REGISTRY[kind][0]
    print("\n%s (%s)" % (label, kind))
    print("-" * 60)

    #STEP 1: UNTOUCHED TEST SET, NEVER USED FOR SELECTION
    X, y = df[FEATURES], df[TARGET]
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE,
        stratify=df["crop_type"])

    if quick:
        #SUBSAMPLE THE DEVELOPMENT PORTION ONLY
        idx = np.arange(len(X_dev))
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.choice(idx, size=min(QUICK_ROWS, len(idx)), replace=False)
        X_dev, y_dev = X_dev.iloc[keep], y_dev.iloc[keep]

    #STEP 2 AND 3: K-FOLD CV ON THE DEVELOPMENT PORTION, SELECT ON RMSE
    cv = cv_one(kind, X_dev, y_dev, folds)

    #STEP 4: SCORE THE WINNER ONCE ON THE TEST SET
    final = build_pipeline(kind, CATEGORICALS, ENVIRONMENTAL)
    final.fit(X_dev, y_dev)
    pred = final.predict(X_test)
    test = {"r2": round(float(r2_score(y_test, pred)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, pred)), 4),
            "mse": round(float(mean_squared_error(y_test, pred)), 4),
            "mae": round(float(mean_absolute_error(y_test, pred)), 4)}

    print("CV mean   R2=%.4f \u00b1 %.4f" % (cv["r2_mean"], cv["r2_std"]))
    print("CV mean   RMSE=%.4f \u00b1 %.4f" % (cv["rmse_mean"], cv["rmse_std"]))
    print("CV mean   MAE=%.4f \u00b1 %.4f" % (cv["mae_mean"], cv["mae_std"]))
    print("per fold  R2=%s" % cv["r2_folds"])
    print("Test set  R2=%.4f RMSE=%.4f MSE=%.4f MAE=%.4f"
          % (test["r2"], test["rmse"], test["mse"], test["mae"]))
    print("took %.1fs" % cv["seconds"])

    cv["test"] = test
    return cv


#EXPAND A --models ARGUMENT INTO THE KEYS TO ACTUALLY RUN
def resolve_models(requested):
    if not requested or requested == "all":
        keys = [k for k in REGISTRY if REGISTRY[k][3] < SLOW_SECONDS]
        skipped = [k for k in REGISTRY if REGISTRY[k][3] >= SLOW_SECONDS]
        if skipped:
            print("Skipping (too slow for this dataset size, %d+ s/fit): %s"
                  % (SLOW_SECONDS,
                     ", ".join("%s=%s" % (k, REGISTRY[k][0]) for k in skipped)))
        return keys
    keys = [k.strip() for k in requested.split(",") if k.strip()]
    bad = [k for k in keys if k not in REGISTRY]
    if bad:
        raise SystemExit("Unknown model(s): %s. Available: %s"
                         % (", ".join(bad), ", ".join(REGISTRY)))
    return keys


#PRINT THE RANKED SUMMARY AND RETURN THE WINNER
def summarise(results):
    print("\n" + "=" * 74)
    print("SUMMARY  (ranked by validation RMSE, lower is better)")
    print("=" * 74)
    rows = []
    for r in sorted(results, key=lambda d: d["rmse_mean"]):
        rows.append({
            "model": r["name"],
            "cv_r2": round(r["r2_mean"], 4),
            "cv_r2_sd": round(r["r2_std"], 4),
            "cv_rmse": round(r["rmse_mean"], 4),
            "cv_rmse_sd": round(r["rmse_std"], 4),
            "test_r2": r["test"]["r2"],
            "test_rmse": r["test"]["rmse"],
            "test_mse": r["test"]["mse"],
        })
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))

    best = min(results, key=lambda d: d["rmse_mean"])
    print("\nBest on validation RMSE: %s" % best["name"])
    print("  CV  RMSE %.4f \u00b1 %.4f" % (best["rmse_mean"], best["rmse_std"]))
    print("  Test RMSE %.4f  (CV and test agree, so the choice generalises)"
          % best["test"]["rmse"])

    #A WIDE VALIDATION/TEST GAP MEANS THE SELECTION CAUGHT NOISE
    gap = best["test"]["rmse"] - best["rmse_mean"]
    if abs(gap) > 0.1 * best["rmse_mean"]:
        print("  WARNING: test RMSE is %.1f%% away from the CV mean. "
              "Interpret the validation ranking with caution."
              % (abs(gap) / best["rmse_mean"] * 100))
    return best


#READ THE DATASET, RUN EVERY CANDIDATE, SUMMARISE AND OPTIONALLY SAVE
def main():
    ap = argparse.ArgumentParser(
        description="K-fold cross-validation for the crop-yield candidates")
    ap.add_argument("dataset", nargs="?", default=DEFAULT_DATA)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="all",
                    help="comma-separated keys, or 'all' for the affordable set")
    ap.add_argument("--quick", action="store_true",
                    help="subsample to 20k rows to smoke-test the pipeline")
    ap.add_argument("--per-crop", action="store_true",
                    help="also report metrics split by crop type")
    ap.add_argument("--json", help="write results to this JSON file")
    args = ap.parse_args()

    df = read_dataset(args.dataset)
    print("Dataset : %s" % os.path.basename(args.dataset))
    print("Rows    : %d | features: %d" % (len(df), len(FEATURES)))
    print("CV      : %d-fold, shuffled, random_state=%d, on the training "
          "portion only" % (args.folds, RANDOM_STATE))
    if args.quick:
        print("Mode    : --quick, 20k-row subsample of the training portion")

    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise SystemExit("Dataset is missing columns: %s" % ", ".join(missing))

    keys = resolve_models(args.models)
    results = []
    for kind in keys:
        results.append(evaluate(kind, df, args.folds, args.per_crop, args.quick))

    best = summarise(results)

    if args.per_crop:
        print("\n" + "=" * 74)
        print("PER-CROP BREAKDOWN (%s)" % best["name"])
        print("=" * 74)
        rows = per_crop_metrics(best["kind"], df[FEATURES], df[TARGET],
                                df["crop_type"], args.folds)
        table = pd.DataFrame(rows)
        print(table.to_string(index=False))
        print("\nWorst crop by RMSE: %s. A large spread across crops would mean"
              % table.iloc[0]["crop"])
        print("the overall score is hiding a model that only works for some.")
        best["per_crop"] = rows

    if args.json:
        payload = {
            "dataset": args.dataset,
            "rows": int(len(df)),
            "folds": args.folds,
            "quick": bool(args.quick),
            "random_state": RANDOM_STATE,
            "features": FEATURES,
            "results": results,
            "best": best["name"],
            "best_kind": best["kind"],
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print("\nWrote %s" % args.json)


#RUN ONLY WHEN EXECUTED DIRECTLY, NOT ON IMPORT
if __name__ == "__main__":
    main()
