#load the toolkit for command lines, folders, files, warnings and dates
import argparse
import os
import sys
import warnings
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             root_mean_squared_error)
from sklearn.model_selection import train_test_split

#THE ITERATION-BUDGET WARNINGS ARE EXPECTED NOISE HERE
warnings.filterwarnings("ignore", category=ConvergenceWarning)

#MAKE THE SHARED PROJECT MODULES IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import read_dataset
from cv import REGISTRY, build_pipeline, cv_one, resolve_models

#THE REPOSITORY ROOT, ONE LEVEL ABOVE model/
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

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

#WHERE THE FITTED PIPELINE IS WRITTEN
MODEL_FILE = os.path.join(ROOT, "model", "crop_yield_model.joblib")

#THE MODELLING DATASET: CLEANED, MEAN-IMPUTED, 15 COLUMNS
DEFAULT_DATA = "crop_yield_data_mean_15col.csv"

#ONE SEED KEEPS THE WHOLE RUN REPRODUCIBLE
RANDOM_STATE = 42


#SELECT THE BEST ALGORITHM BY CROSS-VALIDATION, THEN SAVE IT
def main(dataset=None, folds=5, requested="all", quick=False, select_only=False):
    name = dataset or DEFAULT_DATA

    #THE SHARED LOADER AUTO-DETECTS THE DELIMITER
    df = read_dataset(name)

    #FAIL EARLY AND LOUDLY RATHER THAN DEEP INSIDE SCIKIT-LEARN
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit("Dataset %s is missing columns: %s"
                         % (name, ", ".join(missing)))
    if df[TARGET].isna().any():
        raise SystemExit("Target %s has missing values; clean the data first."
                         % TARGET)

    #SPLIT THE FRAME INTO INPUTS AND OUTCOMES
    y = df[TARGET]
    X = df[FEATURES]
    print("Dataset : %s" % name)
    print("Rows    : %d   Features: %d" % (len(df), X.shape[1]))

    #STEP 1: HOLD OUT THE TEST SET BEFORE ANYTHING ELSE
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, 
        stratify=df["crop_type"])
    print("Split   : %d train / %d test (test set untouched during selection)"
          % (len(X_dev), len(X_test)))

    if quick:
        #SUBSAMPLE THE DEVELOPMENT PORTION ONLY, THE TEST SET STAYS WHOLE
        rng = np.random.default_rng(RANDOM_STATE)
        keep = rng.choice(len(X_dev), size=min(20000, len(X_dev)),
                          replace=False)
        X_dev, y_dev = X_dev.iloc[keep], y_dev.iloc[keep]
        print("Mode    : --quick, %d-row subsample of the training portion"
              % len(X_dev))

    #STEP 2: CROSS-VALIDATE EVERY CANDIDATE ON THE TRAINING PORTION
    kinds = resolve_models(requested)
    print("\nCross-validating %d candidate(s), %d-fold, on the training portion:"
          % (len(kinds), folds))
    results = []
    for kind in kinds:
        #cv_one REFITS THE WHOLE PIPELINE ON EACH FOLD, SO NOTHING LEAKS
        r = cv_one(kind, X_dev, y_dev, folds)
        results.append(r)
        print("  %-40s CV R2=%.4f \u00b1 %.4f   CV RMSE=%.4f \u00b1 %.4f   CV MAE=%.4f \u00b1 %.4f"
              % (r["name"], r["r2_mean"], r["r2_std"],
                 r["rmse_mean"], r["rmse_std"],
                 r["mae_mean"], r["mae_std"]))

    #THE COMPARISON TABLE: THE EVIDENCE FOR THE SELECTION DECISION
    ranked = sorted(results, key=lambda d: d["rmse_mean"])
    print("\nComparison (ranked by validation RMSE, lower is better):")
    print("  %-40s %12s %12s %12s" % ("Model", "CV R2", "CV RMSE", "CV MAE"))
    for r in ranked:
        marker = "  <-- selected" if r is ranked[0] else ""
        print("  %-40s %12.4f %12.4f %12.4f%s"
              % (r["name"], r["r2_mean"], r["rmse_mean"], r["mae_mean"],
                 marker))

    #STEP 3: SELECT ON VALIDATION RMSE, NEVER ON TEST PERFORMANCE
    best = min(results, key=lambda d: d["rmse_mean"])
    print("\nSelected: %s (lowest mean validation RMSE)" % best["name"])

    #STEP 4: SCORE THE WINNER ONCE ON THE TEST SET
    scored = build_pipeline(best["kind"], CATEGORICALS, ENVIRONMENTAL)
    scored.fit(X_dev, y_dev)
    pred = scored.predict(X_test)
    test_scores = {"r2": round(float(r2_score(y_test, pred)), 3),
                   "rmse": round(float(root_mean_squared_error(y_test, pred)), 2),
                   "mse": round(float(mean_squared_error(y_test, pred)), 3),
                   "mae": round(float(mean_absolute_error(y_test, pred)), 2)}
    print("Full model test: R2=%.3f RMSE=%.2f MSE=%.3f MAE=%.2f"
          % (test_scores["r2"], test_scores["rmse"], test_scores["mse"],
             test_scores["mae"]))

    #SAY SO IF THE VALIDATION SCORE DOES NOT TRANSFER
    drift = abs(test_scores["rmse"] - best["rmse_mean"])
    if drift > 0.1 * best["rmse_mean"]:
        print("WARNING : test RMSE differs from the CV mean by %.1f%%. "
              "Treat the validation ranking with caution."
              % (drift / best["rmse_mean"] * 100))

    #REFIT THE WINNER ON EVERYTHING, THEN SAVE
    if select_only:
        print("\n--select-only: model selected, bundle NOT written.")
        return None

    #THE DEPLOYED MODEL IS REFITTED ON 100% OF THE DATA
    final = build_pipeline(best["kind"], CATEGORICALS, ENVIRONMENTAL)
    final.fit(X, y)

    #PER-CROP MEDIAN OF EACH MEASUREMENT, USED TO FILL UNKNOWN VALUES
    medians = df.groupby("crop_type")[ENVIRONMENTAL].median()

    #FEATURE IMPORTANCE ONLY EXISTS FOR THE TREE ENSEMBLES
    importance = {}
    if best["kind"] in ("rf", "tree"):
        names = final.named_steps["prep"].get_feature_names_out()
        top = (pd.Series(final.named_steps["model"].feature_importances_,
                         index=names)
               .sort_values(ascending=False).head(10))
        importance = {k: round(float(v), 4) for k, v in top.items()}

    #THE BUNDLE CARRIES THE PIPELINE, THE MEDIANS AND THE METADATA
    bundle = {
        "pipeline": final,
        "medians": medians,
        "meta": {
            "dataset": name,
            "rows": int(len(df)),
            "features": FEATURES,
            "target": TARGET,
            "trained_on": date.today().isoformat(),
            "model_name": best["name"],
            "model_kind": best["kind"],
            "cv_folds": folds,
            "cv_scores": {r["name"]: {
                "r2": round(r["r2_mean"], 3),
                "r2_std": round(r["r2_std"], 3),
                "rmse": round(r["rmse_mean"], 2),
                "rmse_std": round(r["rmse_std"], 2),
            } for r in results},
            "test_scores": test_scores,
            "top_features": importance,
        },
    }

    #JOBLIB SERIALISES THE ESTIMATORS AND THE PANDAS OBJECTS TOGETHER
    joblib.dump(bundle, MODEL_FILE)
    print("\nSaved to %s" % MODEL_FILE)
    print("  %s | %d rows | trained %s"
          % (best["name"], len(df), date.today().isoformat()))
    if importance:
        print("\nTop features:")
        for k, v in importance.items():
            print("   %-28s %.3f" % (k, v))
    return bundle


#RUN ONLY WHEN EXECUTED DIRECTLY, NOT ON IMPORT
if __name__ == "__main__":
    #EACH FLAG MAPS ONTO ONE ARGUMENT OF main()
    ap = argparse.ArgumentParser(description="Train and save the crop-yield model")
    ap.add_argument("dataset", nargs="?", default=DEFAULT_DATA)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--models", default="all",
                    help="comma-separated candidate keys, or 'all'")
    ap.add_argument("--quick", action="store_true",
                    help="subsample the training portion to 20k rows")
    ap.add_argument("--select-only", action="store_true",
                    help="run the comparison but do not write the bundle")
    a = ap.parse_args()
    main(a.dataset, folds=a.folds, requested=a.models, quick=a.quick,
         select_only=a.select_only)
