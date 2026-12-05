#load the toolkit for folders and files
import os
import sys

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

#MAKE THE SHARED LOADER IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_io import read_dataset

#WHERE AM I
ROOT = os.path.dirname(os.path.abspath(__file__))

#THE CLEANED MODELLING DATASET
DATASET = "crop_yield_data_mean_15col.csv"

#THE ENCODED TABLE
OUTPUT = "crop_yield_data_encoded_15col.csv"

#THE COLUMN BEING PREDICTED
TARGET = "crop_yield_tons"

#THE FIVE WORD-VALUED VARIABLES
CATEGORICAL = ["crop_type", "soil_type", "seed_quality", "irrigation_method",
               "fertilized"]


def main(dataset=None, output=None):
    #FALL BACK TO THE DEFAULTS WHEN NO ARGUMENT IS SUPPLIED
    dataset = dataset or DATASET
    output = output or OUTPUT

    df = read_dataset(dataset)
    print("Dataset: %s" % dataset)

    #FAIL EARLY IF A CATEGORICAL COLUMN IS MISSING
    missing = [c for c in CATEGORICAL if c not in df.columns]
    if missing:
        raise SystemExit("Not in %s: %s" % (dataset, ", ".join(missing)))

    #EVERYTHING THAT IS NEITHER CATEGORICAL NOR THE TARGET IS NUMERIC
    numeric = [c for c in df.columns if c not in CATEGORICAL and c != TARGET]

    #STEP 1: EXPAND EACH CATEGORY INTO ITS OWN 0/1 COLUMN
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    block = enc.fit_transform(df[CATEGORICAL])

    #NAME EACH NEW COLUMN AFTER ITS VARIABLE AND VALUE
    names = [n.replace(" ", "_") for n in enc.get_feature_names_out(CATEGORICAL)]

    #WRAP THE ARRAY BACK INTO A FRAME, KEEPING THE ORIGINAL ROW INDEX
    encoded = pd.DataFrame(block, columns=names, index=df.index)

    #INT8 RATHER THAN INT64: EVERY VALUE IS 0 OR 1
    encoded = encoded.astype("int8")

    print("Rows: %d" % len(df))
    print("Categorical in: %d" % len(CATEGORICAL))

    #SHOW HOW MANY COLUMNS EACH VARIABLE EXPANDED INTO
    for i, c in enumerate(CATEGORICAL):
        cols = [n for n in names if n.startswith(c + "_")]
        print("   %-18s %d values -> %d columns  %s"
              % (c, len(enc.categories_[i]), len(cols),
                 sorted(enc.categories_[i])))

    #STEP 2: REBUILD THE FRAME: INDICATORS, NUMBERS, TARGET LAST
    out = pd.concat([encoded, df[numeric], df[[TARGET]]], axis=1)
    print("\nOutput columns: %d" % out.shape[1])
    print("  indicators    : %d" % len(names))
    print("  numeric       : %d" % len(numeric))
    print("  target        : 1")

    #STEP 3: VERIFY NOTHING WAS LOST OR ALTERED
    assert len(out) == len(df), "row count changed"

    #THE TARGET MUST SURVIVE UNTOUCHED
    assert out[TARGET].equals(df[TARGET]), "target column changed"

    #NUMERIC COLUMNS MUST BE COPIED THROUGH BYTE FOR BYTE
    for c in numeric:
        assert out[c].equals(df[c]), "numeric column %s changed" % c

    for c in CATEGORICAL:
        #EXACTLY ONE ACTIVE INDICATOR PER ROW FOR THIS VARIABLE
        cols = [n for n in names if n.startswith(c + "_")]
        assert (out[cols].sum(axis=1) == 1).all(), \
            "row does not have exactly one %s" % c

        #READ THE CATEGORY BACK OUT AND COMPARE WITH THE ORIGINAL WORD
        rebuilt = out[cols].idxmax(axis=1).str[len(c) + 1:]
        assert rebuilt.equals(df[c].astype(str)), \
            "%s did not round-trip" % c

    print("\nVerified: %d rows unchanged, every row has exactly one active "
          "indicator per variable, all categories round-trip." % len(out))

    #SAVE WITHOUT THE PANDAS ROW LABELS
    out.to_csv(os.path.join(ROOT, output), index=False)
    print("Saved to %s" % output)
    print(out.head().to_string(index=False))


#RUN ONLY WHEN EXECUTED DIRECTLY, TAKING OPTIONAL FILENAMES AS ARGUMENTS
if __name__ == "__main__":
    main(*sys.argv[1:3])
