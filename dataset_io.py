#load the toolkit for folders and files
import os

import pandas as pd
#WHERE AM I
ROOT = os.path.dirname(os.path.abspath(__file__))

#WHERE TO LOOK FOR THE FILE
SEARCH_DIRS = [ROOT, os.path.join(ROOT, "Drafts"), r"C:\Users\Sanele Rondo\OneDrive\Desktop"]

#WHAT CHARACTERS SEPERATE THE VALUES
CANDIDATE_DELIMITERS = [",", ";", "\t", "|"]


#COUNT EACH CANDIDATE IN THE HEADER LINE AND PICK THE MOST COMMON ONE
def detect_delimiter(path):
    #utf-8-sig ALSO STRIPS THE BYTE-ORDER MARK EXCEL WRITES
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        header = fh.readline()

    #AN EMPTY FILE HAS NOTHING TO DETECT, SO USE A COMMA
    if not header.strip():
        return ","

    counts = {d: header.count(d) for d in CANDIDATE_DELIMITERS}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


#FIND A DATASET BY BARE FILENAME IN THE KNOWN FOLDERS
def locate(path):
    #AN EXPLICIT PATH IS TAKEN AT FACE VALUE
    if os.path.isabs(path) or os.path.dirname(path):
        if os.path.isfile(path):
            return path
        raise SystemExit("Dataset not found: %s" % path)

    for folder in SEARCH_DIRS:
        candidate = os.path.join(folder, path)
        if os.path.isfile(candidate):
            return candidate

    raise SystemExit(
        "Dataset not found: %s\nLooked in:\n%s"
        % (path, "\n".join("  %s" % d for d in SEARCH_DIRS)))


#OLD NAME FOR locate(), KEPT SO OLDER SCRIPTS STILL WORK
def resolve(path):
    return locate(path)


#READ A CSV AND WORK OUT ITS DELIMITER
def read_dataset(path):
    full = locate(path)
    sep = detect_delimiter(full)
    df = pd.read_csv(full, sep=sep, encoding="utf-8-sig")

    #ONE COLUMN MEANS THE DELIMITER GUESS WAS WRONG
    if df.shape[1] == 1:
        raise SystemExit(
            "%s parsed to a single column using delimiter %r. Its header "
            "looks like: %s"
            % (os.path.basename(full), sep, str(df.columns[0])[:120]))

    return df


#PRINT THE ONE-LINE BANNER EVERY SCRIPT STARTS WITH
def describe(df, name):
    print("Dataset: %s | %d rows | %d columns"
          % (name, len(df), df.shape[1]))
