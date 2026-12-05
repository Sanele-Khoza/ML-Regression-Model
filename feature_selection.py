#FEATURE SELECTION FOR THE CROP-YIELD DATA
#RUN:  python feature_selection.py [dataset.csv] [--json report.json]
#DEFAULT DATASET: THE CLEANED 15-COLUMN FILE
#
#METHODS COMPARED:
#  1. f_regression      (linear relevance, SelectKBest-style ranking)
#  2. mutual information (any monotone/curved relevance)
#  3. Lasso coefficients (shrunken linear weights, standardised)
#  4. Random Forest importances (non-linear, impurity-based)
#  5. Recursive Feature Elimination on a linear base estimator
#
#EACH METHOD RANKS EVERY FEATURE 1..N. THE FINAL SCORE IS THE MEAN RANK
#ACROSS METHODS (LOWER = BETTER). RESULTS ARE PRINTED AND, WITH --json,
#WRITTEN TO A REPORT FILE.

import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import (RFECV, f_regression,
                                       mutual_info_regression)
from sklearn.linear_model import Lasso
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_io import read_dataset

#THE MODELLING DATASET BY DEFAULT, OVERRIDABLE ON THE COMMAND LINE
DATA = (sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--")
        else "crop_yield_data_mean_15col.csv")
TARGET = "crop_yield_tons"
RANDOM_STATE = 42
JSON_OUT = (sys.argv[sys.argv.index("--json") + 1]
            if "--json" in sys.argv else None)


def load_X_y():
    df = read_dataset(DATA)
    print("Dataset: %s | %d rows | %d columns"
          % (DATA, len(df), df.shape[1]))

    if TARGET not in df.columns:
        raise SystemExit("No target column %r in %s" % (TARGET, DATA))

    #ROWS WITHOUT A TARGET ARE USELESS FOR SUPERVISED SELECTION
    df = df.dropna(subset=[TARGET]).copy()
    y = df[TARGET]

    #THE SHARED LOADER FEEDS THE MODEL THE RAW FRAME; IMPUTE HERE SO THE
    #SCRIPT ALSO RUNS ON UN-CLEANED FILES WITHOUT PRODUCING NaN FEATURES
    numeric = [c for c in df.columns
               if c != TARGET and pd.api.types.is_numeric_dtype(df[c])
               and df[c].nunique() > 1]
    for c in numeric:
        df[c] = df[c].fillna(df[c].median())

    categorical = [c for c in df.columns
                   if c != TARGET and not pd.api.types.is_numeric_dtype(df[c])
                   and df[c].nunique() > 1]
    drop = [c for c in df.columns
            if c != TARGET and c not in numeric and c not in categorical]
    if drop:
        print("Ignored (constant/other): %s" % ", ".join(drop))
        df = df.drop(columns=drop)

    X = df[[c for c in df.columns if c != TARGET]]
    return df, X, y, numeric, categorical


#ONE-HOT EXPANDS CATEGORICAL COLUMNS; EVERY ENCODED BINARY BELONGS TO ITS
#ORIGINAL FATHER COLUMN, AND WE AGGREGATE BY TAKING THE MAX CHILD SCORE
def encode(X, numeric, categorical):
    prep = ColumnTransformer([
        ("num", "passthrough", numeric),
        ("ohe", OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
         categorical),
    ], sparse_threshold=0)
    mat = prep.fit_transform(X)
    names = prep.get_feature_names_out().tolist()
    #A FATHER COLUMN IS ANY INPUT COLUMN, NUMERIC OR CATEGORICAL
    father = numeric + categorical
    return mat, names, father


#MAP EVERY ENCODED COLUMN BACK TO ITS ORIGINAL COLUMN AND TAKE THE MAX SCORE
def aggregate_by_father(father, names, scores):
    out = {}
    for name, score in zip(names, scores):
        f = name.split("__")[1] if "__" in name else name
        if f in father:
            out[f] = max(out.get(f, float("-inf")), score)
    return out


def main():
    df, X, y, numeric, categorical = load_X_y()
    mat, names, father = encode(X, numeric, categorical)
    print("Encoded matrix: %d rows x %d columns (one-hot expands the "
          "categoricals)" % (mat.shape[0], mat.shape[1]))

    #EVERY SELECTOR WRITES ITS RAW SCORE; RANKING HAPPENS AFTERWARDS
    scores = {}

    #1) F-REGRESSION ------------------------------------------------------
    fv, _ = f_regression(mat, y)
    scores["f_regression"] = aggregate_by_father(
        father, names, fv)

    #2) MUTUAL INFORMATION ------------------------------------------------
    miv = mutual_info_regression(mat, y, random_state=RANDOM_STATE)
    scores["mutual_info"] = aggregate_by_father(
        father, names, miv)

    #3) LASSO (STANDARDISED, SMALL ALPHA TO KEEP IT STABLE) ---------------
    Xs = StandardScaler().fit_transform(mat)
    lasso = Lasso(alpha=0.002, max_iter=20000, random_state=RANDOM_STATE)
    lasso.fit(Xs, y)
    scores["lasso"] = aggregate_by_father(
        father, names, np.abs(lasso.coef_))

    #4) RANDOM FOREST IMPORTANCE ------------------------------------------
    rf = RandomForestRegressor(n_estimators=100, n_jobs=-1,
                               random_state=RANDOM_STATE)
    rf.fit(mat, y)
    scores["rf"] = aggregate_by_father(
        father, names, rf.feature_importances_)

    #5) RECURSIVE FEATURE ELIMINATION (CV CHOOSES THE CUT-OFF) -------------
    rfecv = RFECV(Lasso(alpha=0.002, max_iter=20000), cv=5, n_jobs=-1,
                  scoring="neg_mean_squared_error")
    rfecv.fit(mat, y)
    rank_vals = rfecv.ranking_
    #LOWER RFE RANK = BETTER (1 = SURVIVED); INVERT SO HIGH = BETTER, THEN
    #CONVERT TO THE SAME MAX-AGGREGATION THE OTHERS USE
    inv = (rank_vals.max() + 1) - rank_vals
    scores["rfe"] = aggregate_by_father(father, names, inv)

    #BUILD THE SUMMARY ----------------------------------------------------
    #RAW SCORES ARE COMPARED ACROSS METHODS ONLY BY THEIR RELATIVE ORDER, SO
    #RANK EACH METHOD'S FEATURE SCORES 1..N (1 = BEST) AND AVERAGE THE RANKS
    score_df = pd.DataFrame(scores)
    rank_df = score_df.rank(ascending=False, method="min")
    summary = pd.DataFrame({
        "score_mean": score_df.mean(axis=1),
        "score_std": score_df.std(axis=1),
        "method_counts": score_df.gt(0).sum(axis=1),
        "mean_rank": rank_df.mean(axis=1),
    })
    #MERGE THE RAW METHOD SCORES BACK IN SO THE TABLE SHOWS THEM TOO
    summary = summary.join(score_df)
    summary["rank"] = summary["mean_rank"].rank(method="min").astype(int)
    summary = summary.sort_values(["rank", "mean_rank", "score_mean"],
                                  ascending=[True, True, False])

    cols = ["rank", "mean_rank", "score_mean", "score_std", "method_counts"] \
        + list(scores.keys())
    print()
    print("=" * 90)
    print("FEATURE SUMMARY (mean of each method's rank across features; "
          "1 = best feature in nearly every method)")
    print("=" * 90)
    print(summary[cols].to_string(float_format=lambda v: "%.4f" % v))
    print()

    #CONSENSUS TOP 10 -----------------------------------------------------
    n = min(10, len(summary))
    print("=" * 90)
    print("TOP %d CONSENSUS FEATURES (lowest mean rank across methods)"
          % n)
    print("=" * 90)
    top = summary.index[:n].tolist()
    for i, c in enumerate(top, 1):
        print("%2d. %-22s mean_rank %.2f  (nonzero in %d/%d methods)"
              % (i, c, summary.loc[c, "mean_rank"],
                 int(summary.loc[c, "method_counts"]), len(scores)))

    #REPORT ---------------------------------------------------------------
    if JSON_OUT:
        payload = {
            "dataset": DATA,
            "rows": int(len(mat)),
            "target": TARGET,
            "columns": int(mat.shape[1]),
            "method_scores": {k: {c: float(v) for c, v in d.items()}
                              for k, d in scores.items()},
            "summary": {c: {k: (float(v) if isinstance(v, (int, float))
                                else v) for k, v in row.items()}
                        for c, row in summary.iterrows()},
            "top_consensus": top,
        }
        with open(JSON_OUT, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print()
        print("Report written to %s" % JSON_OUT)


if __name__ == "__main__":
    main()