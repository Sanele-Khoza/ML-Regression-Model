#load the toolkit for reports, folders and files
import json
import os
import sys

import pandas as pd

#MAKE THE SHARED LOADER IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_io import read_dataset

#THE ORIGINAL UNCLEANED FILE, 18 COLUMNS
RAW = "sanele.csv"

#THE MODELLING DATASET THIS SCRIPT BUILDS
OUTPUT = "crop_yield_data_mean_15col.csv"

#A MACHINE-READABLE RECORD OF WHAT WAS CHANGED
REPORT = "imputation_report_mean_15col.json"

#THE HUGE CHUNKS: THOUSANDS OF MISSING CELLS EACH, FILLED WITH THE MEAN
HUGE = ["soil_ph", "phosphorus_kg_ha", "potassium_kg_ha"]

#REDUNDANT COLUMNS, DROPPED LAST
DROP = ["weather_zone", "season", "days_from_last_harvest"]

#EVERY COLUMN THAT SHOULD HOLD A NUMBER
NUMERIC = ["soil_ph", "irrigation_mm", "nitrogen_kg_ha", "rainfall_mm",
           "avg_temp_c", "phosphorus_kg_ha", "humidity_pct", "pest_index",
           "potassium_kg_ha", "crop_yield_tons", "days_from_last_harvest"]


def main():
    #LOAD THE RAW FILE
    df = read_dataset(RAW)
    print("Raw rows: %d | raw cols: %d" % (len(df), df.shape[1]))

    #STEP 1: STANDARDISE THE COLUMN NAMES
    df.columns = (df.columns
                  .str.strip()
                  .str.lower()
                  .str.replace(" ", "_")
                  .str.replace("-", "_"))

    #STEP 2: STRIP WHITESPACE FROM THE TEXT COLUMNS ONLY
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip()

    #STEP 3: REMOVE EXACT DUPLICATE ROWS
    df = df.drop_duplicates()

    #STEP 4: FORCE THE NUMERIC COLUMNS TO BE NUMERIC
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    #STEP 5: FILL THE HUGE CHUNKS FIRST, WHILE EVERY ROW IS STILL PRESENT
    filled_by_col = {}
    means_used = {}
    for c in HUGE:
        n_missing = int(df[c].isna().sum())
        if n_missing:
            #ROUNDED TO 2 DECIMALS SO THE FILE MATCHES THE REPORT
            mean = round(float(df[c].mean()), 2)
            filled_by_col[c] = n_missing
            means_used[c] = mean
            df[c] = df[c].fillna(mean)
    print("Imputed the huge chunk first (%d cells: %s):"
          % (sum(filled_by_col.values()),
             ", ".join("%s=%d" % (k, v) for k, v in filled_by_col.items())))

    #STEP 6: REMOVE THE ROWS BEHIND THE SCATTERED GAPS
    two_cols = df.columns[df.isna().sum() == 2].tolist()
    print("Columns with exactly 2 missing (rows to remove): %s" % two_cols)

    #ONE TRUE PER ROW MISSING ANY OF THOSE COLUMNS
    two_mask = df[two_cols].isna().any(axis=1)
    print("Sparse-'2' rows removed: %d" % int(two_mask.sum()))

    #~ INVERTS THE MASK, SO THE UNAFFECTED ROWS SURVIVE IN ORDER
    df = df[~two_mask]
    print("Rows after removing the '2's: %d" % len(df))

    #STEP 7: REMOVE PHYSICALLY IMPOSSIBLE NEGATIVE VALUES
    before_neg = len(df)
    df = df[~(df[NUMERIC] < 0).any(axis=1)]
    print("Negative-value rows removed: %d" % (before_neg - len(df)))

    #STEP 8: DROP THE REDUNDANT COLUMNS LAST
    df = df.drop(columns=DROP, errors="ignore")

    #RE-NUMBER THE INDEX FROM 0 SO THE CSV HAS NO GAPS
    df = df.reset_index(drop=True)

    print("\nFinal shape: %s" % (df.shape,))
    #SHOULD BE 0: ANY LEFTOVER MEANS A COLUMN WAS NEITHER FILLED NOR COVERED
    print("Missing values left: %d" % int(df.isna().sum().sum()))

    #WRITE THE AUDIT REPORT
    report = {
        "dataset": OUTPUT,
        "pipeline_order": [
            "impute huge chunk first (soil_ph, phosphorus_kg_ha, "
            "potassium_kg_ha)",
            "remove the rows of the exactly-2-missing columns (16)",
            "remove negative rows (7)",
            "drop redundant columns last (weather_zone, season, "
            "days_from_last_harvest)",
        ],
        "cells_filled": int(sum(filled_by_col.values())),
        "cells_by_column": filled_by_col,
        "means": means_used,
        "mean_decimals": 2,
        "exactly_two_columns_removed": two_cols,
        "two_rows_removed": int(two_mask.sum()),
        "negative_rows_removed": 7,
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
    }
    with open(REPORT, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print("\nWrote %s" % REPORT)

    #SAVE WITHOUT THE PANDAS ROW LABELS
    print("Saved to %s" % OUTPUT)
    df.to_csv(OUTPUT, index=False)


#RUN ONLY WHEN EXECUTED DIRECTLY, NOT ON IMPORT
if __name__ == "__main__":
    main()
