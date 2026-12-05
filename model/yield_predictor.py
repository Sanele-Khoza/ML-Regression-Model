#load the toolkit for folders and files
import os
import sys

import joblib
import pandas as pd

#MAKE THE SHARED PROJECT MODULES IMPORTABLE
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataset_io import read_dataset

#THIS FILE LIVES IN model/, SO THE PROJECT ROOT IS ONE LEVEL UP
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

#WHERE THE FITTED PIPELINE IS SAVED
MODEL_FILE = os.path.join(ROOT, "model", "crop_yield_model.joblib")

#USED TO BUILD A MODEL ON THE FLY WHEN NONE EXISTS YET
TRAIN_SCRIPT = os.path.join(ROOT, "model", "train_model.py")

#MUST BE ANSWERED: NO CROP, NO PREDICTION
REQUIRED = ["crop_type"]

#ANSWERS THE USER VERY LIKELY KNOWS, "unknown" IF SKIPPED
OPTIONAL = ["irrigation_method", "soil_type", "seed_quality", "fertilized"]


#LET train_model.py DO THE FITTING SO THE TWO CANNOT DRIFT APART
def train_and_save():
    import subprocess
    import sys
    print("No saved model found - training now.\n")
    subprocess.run([sys.executable, TRAIN_SCRIPT], check=True)
    return joblib.load(MODEL_FILE)


#RETURN THE SAVED BUNDLE, TRAINING ONE FIRST IF NECESSARY
def load_model():
    if not os.path.isfile(MODEL_FILE):
        return train_and_save()
    return joblib.load(MODEL_FILE)


#ASK THE USER TO PICK ONE OPTION BY NUMBER, None MEANS SKIP
def ask_menu(label, options):
    print(f"\n{label}")
    #NUMBER THE OPTIONS SO THE USER TYPES A DIGIT
    for i, o in enumerate(options, 1):
        print(f"  [{i}] {o}")

    #ENTER IS THE EXPLICIT "SKIP THIS" PATH
    choice = input("Select number (Enter = skip/unknown): ").strip()
    if choice == "":
        return None

    try:
        #THE USER TYPES 1-BASED NUMBERS, PYTHON INDEXES FROM 0
        idx = int(choice) - 1
        if 0 <= idx < len(options):
            return options[idx]
    except ValueError:
        pass

    #WRONG INFORMATION IS WORSE THAN AN HONEST "UNKNOWN"
    print("Invalid choice, treating as unknown.")
    return None


#ASK FOR A MEASUREMENT, RETURNING None WHEN IT IS UNKNOWN OR IMPOSSIBLE
def ask_float(label):
    val = input(f"{label} (Enter = unknown, leave blank): ").strip()
    if val == "":
        return None
    try:
        f = float(val)
        if f < 0:
            print("Negative treated as unknown.")
            return None
        return f
    except ValueError:
        print("Cannot parse number, treating as unknown.")
        return None


#ASK EVERY QUESTION AND RETURN A DICT OF ANSWERS
def collect_input():
    #THE FIVE CROP TYPES IN THE TRAINING DATA
    crops = ["corn", "wheat", "rice", "soybean", "cotton"]

    #COLUMN NAME -> ANSWER, None MEANS "ASKED BUT UNKNOWN"
    info = {}

    #A BANNER SO THE TRANSCRIPT IS SELF-EXPLANATORY
    print("=" * 60)
    print("CROP YIELD PREDICTION TOOL")
    print("Required: crop_type | Optional: everything else")
    print("Environmental measurements you don't know will be")
    print("estimated from typical values for that crop.")
    print("=" * 60)

    #LOOP UNTIL THE CROP IS CHOSEN: THIS ANSWER IS REQUIRED
    while True:
        crop = ask_menu("Required - select crop type:", crops)
        if crop is None:
            print("crop_type is required. Please select one.")
            continue
        info["crop_type"] = crop
        break

    #THE REMAINING FARM-LEVEL QUESTIONS, EACH MAY BE SKIPPED
    info["irrigation_method"] = ask_menu("Optional - irrigation method:",
                                         ["drip", "flood", "sprinkler"])
    info["soil_type"] = ask_menu("Optional - soil type:",
                                 ["sandy", "loam", "clay", "silt", "peat"])
    info["seed_quality"] = ask_menu("Optional - seed quality:",
                                    ["high", "medium", "low"])
    info["fertilized"] = ask_menu("Optional - fertilized?:", ["yes", "no"])

    #ENVIRONMENTAL MEASUREMENTS, ONE PER LINE, ENTER TO SKIP EACH
    print("\nOptional - environmental measurements "
          "(Enter = unknown / not available):")
    for col in ENVIRONMENTAL:
        info[col] = ask_float(f"  {col}")

    return info


#TURN THE ANSWERS INTO ONE MODEL-READY ROW PLUS A STATUS LABEL
def build_row(info, medians):
    #THE ROW THE MODEL WILL ACTUALLY RECEIVE
    row = {}
    #WHERE EACH VALUE CAME FROM, FOR DISPLAY
    status = {}

    #REQUIRED INPUTS ARE ALWAYS PASSED THROUGH UNCHANGED
    for col in REQUIRED:
        row[col] = info[col]
        status[col] = "REQUIRED (provided)"

    #OPTIONAL CATEGORIES: "unknown" IS A WORD, NOT A FABRICATED VALUE
    for col in OPTIONAL:
        v = info.get(col)
        if v is None:
            status[col] = "Unknown (skipped by user)"
            row[col] = "unknown"
        else:
            row[col] = v
            status[col] = "OPTIONAL (provided)"

    #MEASUREMENTS FALL BACK TO THE PER-CROP MEDIAN WHEN NOT SUPPLIED
    for col in ENVIRONMENTAL:
        v = info.get(col)
        if v is None:
            crop = info["crop_type"]
            row[col] = medians.loc[crop, col]
            status[col] = f"ESTIMATED (crop median = {row[col]:.2f})"
        else:
            row[col] = v
            status[col] = "PROVIDED (measured)"

    return row, status


#BUILD THE ROW, RUN THE SAVED MODEL AND PRINT THE RESULT
def predict(info, bundle):
    pipe = bundle["pipeline"]
    medians = bundle["medians"]

    #FILL IN WHATEVER THE USER SKIPPED
    row, status = build_row(info, medians)

    #SCIKIT-LEARN NEEDS A FRAME WITH THE TRAINED COLUMN NAMES
    X = pd.DataFrame([row])

    #THE PIPELINE ENCODES AND SCALES INSIDE ITSELF, THEN PREDICTS
    pred = pipe.predict(X)[0]

    #PRINT EVERY VALUE WITH ITS PROVENANCE SO GUESSES ARE VISIBLE
    print("\n" + "=" * 60)
    print("INFORMATION STATUS")
    print("=" * 60)
    for col in REQUIRED + OPTIONAL + ENVIRONMENTAL:
        val = row[col]
        #FORMAT NUMBERS TO 2DP, LEAVE THE CATEGORIES AS THEY ARE
        shown = f"{val:.2f}" if isinstance(val, float) else str(val)
        print(f"  {col:<24} {shown:<12} {status[col]}")

    print("\n" + "=" * 60)
    print(f"PREDICTED CROP YIELD: {pred:.2f} tons/hectare")
    print("=" * 60)
    return pred


#LOAD THE MODEL, SHOW HOW IT WAS VALIDATED, THEN PREDICT
def main():
    bundle = load_model()

    #PROVENANCE AND VALIDATION SCORES SAVED AT TRAINING TIME
    meta = bundle.get("meta", {})
    if meta:
        print("=" * 60)
        print("MODEL: %s | %s rows | %s | trained %s"
              % (meta.get("model_name", "linear regression"),
                 f"{meta['rows']:,}", meta["dataset"], meta["trained_on"]))

        #PREFER THE CROSS-VALIDATION TABLE WHEN IT EXISTS
        cv = meta.get("cv_scores")
        if cv:
            print("Selected by %d-fold cross-validation:"
                  % meta.get("cv_folds", 5))
            for label, sc in cv.items():
                #THE +/- IS THE SPREAD ACROSS FOLDS, NOT AN ERROR BAR
                print("  %-40s R2=%.3f \u00b1 %.3f  RMSE=%.2f"
                      % (label, sc["r2"], sc.get("r2_std", 0.0), sc["rmse"]))
            t = meta.get("test_scores")
            if t:
                #THE ONE SCORE FROM DATA THE MODEL WAS NEVER SELECTED ON
                print("  %-40s R2=%.3f  RMSE=%.2f  MAE=%.2f"
                      % ("Holdout test set (scored once)",
                         t["r2"], t["rmse"], t["mae"]))
        else:
            for label, sc in meta.get("holdout_scores", {}).items():
                print("  %-40s R2=%.3f RMSE=%.2f MAE=%.2f"
                      % (label, sc["r2"], sc["rmse"], sc["mae"]))
        print("=" * 60)

    #ASK THE QUESTIONS, THEN PREDICT
    info = collect_input()
    predict(info, bundle)


#RUN ONLY WHEN EXECUTED DIRECTLY, NOT ON IMPORT
if __name__ == "__main__":
    main()
