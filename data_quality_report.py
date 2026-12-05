#DATA QUALITY CHECK: DUPLICATES AND MISSING VALUES
#RUN:  python data_quality_report.py [dataset.csv]
#LOADS THE 15-COLUMN DATASET BY DEFAULT

import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_io import read_dataset

#THE MODELLING DATASET BY DEFAULT, OVERRIDABLE ON THE COMMAND LINE
DATA = sys.argv[1] if len(sys.argv) > 1 else "crop_yield_data_mean_15col.csv"


def main():
    df = read_dataset(DATA)
    print("Dataset: %s | %d rows | %d columns"
          % (DATA, len(df), df.shape[1]))
    print()

    #MISSING VALUES -------------------------------------------------------
    print("=" * 60)
    print("MISSING VALUES")
    print("=" * 60)
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("None - every cell is filled.")
    else:
        table = pd.DataFrame({
            "column": missing.index,
            "missing": missing.values,
            "pct": (missing.values / len(df) * 100).round(2),
        })
        print(table.to_string(index=False))
    print()
    print("Total missing cells: %d (%.4f%% of %s cells)"
          % (int(df.isna().sum().sum()),
             df.isna().sum().sum() / (len(df) * df.shape[1]) * 100,
             len(df) * df.shape[1]))
    print()

    #DUPLICATE ROWS -------------------------------------------------------
    print("=" * 60)
    print("DUPLICATE ROWS")
    print("=" * 60)
    dups = df.duplicated()
    print("Exact duplicate rows : %d" % int(dups.sum()))
    print("Unique rows          : %d" % int(len(df) - dups.sum()))
    print()

    full_dup = df[df.duplicated(keep=False)]
    if not full_dup.empty:
        #WHICH COLUMN(S) CARRY THE REPEATED VALUES?
        repeat_cols = [c for c in df.columns
                       if full_dup[c].nunique() < len(full_dup)]
        print("Columns that contain the repeated values:")
        for c in repeat_cols:
            print("  %-22s %d distinct values in the %d duplicate rows"
                  % (c, full_dup[c].nunique(), len(full_dup)))
        print()
        print("Duplicate row groups (first 10):")
        print(full_dup.drop_duplicates().head(10).to_string(index=False))
        print()

    #PARTIAL DUPLICATES: ALL COLUMNS EXCEPT crop_yield_tons --------------
    print("=" * 60)
    print("PARTIAL DUPLICATES (same inputs, different yield)")
    print("=" * 60)
    keys = [c for c in df.columns if c != "crop_yield_tons"]
    partial = df.duplicated(subset=keys)
    print("Rows sharing inputs but differing in yield: %d" % int(partial.sum()))
    if partial.any():
        grouped = (df[partial].groupby(keys)[["crop_yield_tons"]]
                   .agg(["count", "min", "max", "mean"]))
        grouped.columns = ["count", "min", "max", "mean"]
        print("\nYield spread within repetition groups "
              "(first 10 of %d groups):" % len(grouped))
        print(grouped.head(10).to_string())
    print()

    #MINI SUMMARY ---------------------------------------------------------
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print("Rows       : %d" % len(df))
    print("Columns    : %d" % df.shape[1])
    print("Missing    : %d cells" % int(df.isna().sum().sum()))
    print("Dup rows   : %d" % int(dups.sum()))
    print("Sane enough to model: %s"
          % ("YES" if df.isna().sum().sum() == 0 and not dups.any()
             else "check the rows above"))


if __name__ == "__main__":
    main()