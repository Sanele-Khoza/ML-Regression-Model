<<<<<<< HEAD
# ML-Regression-Model
A regression-based machine learning project that predicts crop yield using agricultural and weather-related features. The project includes data preprocessing, exploratory analysis, model development, evaluation, and visualisation of prediction results to assist farmers and agricultural stakeholders in making data-driven decisions.
||||||| (empty tree)
=======
# Crop Yield Model — Machine Learning Regression Project

Predicts crop yield (`crop_yield_tons`) from agricultural inputs.

**The pipeline in one line:** raw uncleaned data → clean → mean-impute →
encode → cross-validate four algorithms → deploy the winner → predict.

---

## Presentation order

If you are presenting this, walk the files in this order. Everything else in the
repository is either a helper or an archived draft.

### Part 1 — How we cleaned the data

| # | File | What it does |
|---|---|---|
| 1 | `dataset_io.py` | Shared loader. Auto-detects the delimiter and finds the file. |
| 2 | `clean_crop_yield_data_mean_15col.py` | **Imputing + removing.** Produces the modelling dataset. |
| 3 | `clean_crop_yield_data_mean_18col.py` | Same cleaning, keeps all 18 columns, for the weather/season regression. |
| 4 | `remove_weather_season.py` | **Removing** the three redundant columns. Cross-checks script 2. |
| 5 | `encode_categorical_15col.py` | **Encoding** the five word-valued columns into 0/1 indicators. |

### Part 2 — How we trained the model

| # | File | What it does |
|---|---|---|
| 6 | `model/cv.py` | The four candidate algorithms + 5-fold cross-validation. |
| 7 | `model/train_model.py` | Holdout split, select on CV, score once on holdout, save bundle. |
| 8 | `model/model_comparison.py` | Which feature set actually matters. |
| 9 | `model/yield_predictor.py` | Interactive prediction demo. |
| 10 | `model/regression_all.py` | Plain OLS, for interpretable coefficients. |
| 11 | `model/regression_no_weather_season.py` | OLS without the redundant columns. |
| 12 | `model/regression_weather_season.py` | OLS focused on weather and season. |
| 13 | `model/build_notebook.py` | Regenerates the narrated notebook. |

---

## Quick start

```powershell
# 1. Rebuild the modelling dataset from the raw data (~2 min)
python clean_crop_yield_data_mean_15col.py

# 2. Cross-validate the candidates and train (~13 min)
python model/train_model.py

# 3. Predict
python model/yield_predictor.py
```

For a fast smoke test that exercises every step, add `--quick` (uses a 20,000-row
subsample, ~1–2 min):

```powershell
python clean_crop_yield_data_mean_15col.py   # no quick flag, but it is fast enough
python model/train_model.py --quick
python model/cv.py --folds 3 --quick
```

---

## The data

### Raw input

`crop_yield_data.csv` — 247,321 rows × 18 columns, semicolon-delimited,
**74,521 missing cells**, 0 duplicate rows.

The loader finds this file in the project root or in `Drafts/`, so the pipeline
runs either way.

### The key insight about the missing values

The 74,521 missing cells are **not** spread evenly. They fall into two groups
that need opposite treatments:

| Group | Columns | Cells | Treatment |
|---|---|---|---|
| **Huge chunks** | `soil_ph`, `phosphorus_kg_ha`, `potassium_kg_ha` | 74,505 | Fill with the column mean |
| **Scattered** | `irrigation_mm`, `nitrogen_kg_ha`, `rainfall_mm`, `avg_temp_c`, `humidity_pct`, `pest_index`, `days_from_last_harvest` | 16 | Delete the 16 affected rows |

Treating both groups the same way is what destroys a dataset. Deleting the rows
behind the huge chunks would throw away ~30% of the records. Imputing the
scattered cells would invent data where almost nothing was missing.

### Cleaning order, and why it is that order

`clean_crop_yield_data_mean_15col.py` runs these steps in a specific sequence:

1. **Standardise column names** — trim, lowercase, spaces and hyphens to
   underscores. Without this, `"Soil Type"` and `"soil_type"` look like two
   different columns.
2. **Strip whitespace from text values** — using `.str.strip()`, *not*
   `.astype(str)`. The original cleaner converted to string first, which turned
   real `NaN` into the literal text `"nan"`, and that survived `.dropna()`.
3. **Drop duplicate rows** — exact matches only.
4. **Coerce numeric columns** with `errors="coerce"`, so blanks and stray
   characters become real missing values.
5. **Impute the huge chunks FIRST.** Done while every row is still present, so
   the mean reflects the whole column rather than an already-filtered subset.
6. **Delete the 16 rows behind the scattered gaps.** These columns have no gaps
   left to impute, so row removal is now the only honest option.
7. **Delete 7 rows with negative values** — physically impossible readings.
8. **Drop the redundant columns last**, once all row-level work is done.

Result: **247,298 rows × 15 columns, 0 missing.**

Nothing is imputed for `crop_yield_tons`. Guessing the value being predicted
would be inventing the answer, so rows missing their own yield are removed.

### The three dropped columns

| Column | Why it goes |
|---|---|
| `weather_zone` | Overlaps with `rainfall_mm`, `avg_temp_c`, `humidity_pct`. A zone is largely a label for those readings, so keeping both invites collinearity. |
| `season` | Overlaps with the calendar and with the weather readings. |
| `days_from_last_harvest` | Overlaps with crop rotation. |

The practical argument is stronger than the statistical one: a farmer using the
predictor cannot supply a weather zone, and should not have to. A variable that
cannot be measured at prediction time cannot be a predictor.

### The honest cost of mean imputation

Mean imputation keeps the dataset large and is simple to reproduce. The cost is
real: filling thousands of cells with one constant flattens the distribution of
those columns, because every previously varied value in the gap becomes
identical. `imputation_report_mean_15col.json` records exactly which cells were
filled and with what, so the trade-off can be inspected rather than taken on
trust.

### Why `remove_weather_season.py` exists

It drops the same three columns by a different route. Running it confirms its
output matches `crop_yield_data_mean_15col.csv` exactly — two independent paths to
the same dataset should agree, and if they ever stop agreeing, one pipeline
changed unnoticed. The script runs that comparison automatically.

### About `encode_categorical_15col.py`

Five of the fifteen columns hold words: `crop_type`, `soil_type`, `seed_quality`,
`irrigation_method`, `fertilized`. One-hot encoding turns each into its own 0/1
column (18 indicators from 5 columns, giving 28 columns total).

**The modelling scripts do not read the encoded file.** They encode inside the
model pipeline instead, because encoding must be refitted on every training fold.
Encoding once up front on all the data would leak validation information into
training. The encoded CSV is for inspection and for tools like SAS or Excel.

---

## Features

- **Target:** `crop_yield_tons`
- **User-known inputs (5):** `crop_type`, `irrigation_method`, `soil_type`,
  `seed_quality`, `fertilized`
- **Environmental measurements (9):** `soil_ph`, `irrigation_mm`,
  `nitrogen_kg_ha`, `rainfall_mm`, `avg_temp_c`, `phosphorus_kg_ha`,
  `humidity_pct`, `pest_index`, `potassium_kg_ha`

Unknown environmental measurements are estimated from **per-crop medians** at
prediction time — never replaced with 0, because 0 means something real for
several of these columns and would produce a confident nonsense answer.

---

## Algorithms

Four candidates, defined in `model/cv.py` (`REGISTRY`):

| Algorithm | Why it is in |
|---|---|
| Linear Regression | Unpenalised baseline — shows how much plain OLS can explain |
| Decision Tree | One flexible model, fully readable |
| Random Forest (200 trees) | Ensemble, robust |
| Gradient Boosting (`HistGradientBoostingRegressor`) | Ensemble, usually strongest on tabular data |

Ridge, MLP and SVR were considered and deliberately excluded. Ridge would blur
the unpenalised baseline. An MLP needs more hyperparameter tuning than this
analysis can justify. SVR is impractical at 247,298 rows.

---

## How training works

`model/train_model.py` follows an order that is the whole point of the exercise:

1. **Hold out 20% as an untouched test set**, stratified on `crop_type`
   (`random_state=42`).
2. **Run 5-fold cross-validation on the training portion only**, across all four
   candidates.
3. **Select on validation RMSE** — never on test performance.
4. **Score the winner once on the test set**, only after selection is final.
5. **Refit the winner on all 247,298 rows** and save it to
   `model/crop_yield_model.joblib` with the per-crop medians and metadata.

Why the order matters: running the CV over the full dataset would leak test
information into model selection, which makes the final number meaningless.

### Results (5-fold CV on `crop_yield_data_mean_15col.csv`)

| Algorithm | CV R² | CV RMSE | Test R² | Test RMSE |
|---|---|---|---|---|
| **Gradient boosting** | **0.826 ± 0.001** | **1.84 ± 0.01** | **0.828** | **1.83** |
| Random forest | 0.800 ± 0.002 | 1.97 ± 0.01 | 0.806 | 1.96 |
| Decision tree | 0.556 ± 0.004 | 2.94 ± 0.01 | 0.569 | 2.91 |
| Linear regression | 0.438 ± 0.001 | 3.31 ± 0.01 | 0.447 | 3.30 |

CV and test scores agree closely, which is the evidence that the selection
generalised rather than fitted the holdout.

Linear regression explains ≈ 44% of yield variance. The five user-known inputs
alone nearly match that (CV R² 0.365 vs 0.441), which is why the predictor never
demands a measurement a farmer cannot supply.

---

## Live prediction demo

```powershell
python model/yield_predictor.py
```

Only `crop_type` is required (corn, wheat, rice, soybean, cotton). Everything
else is optional — press Enter to leave a value unknown and the tool fills it
from that crop's median, showing you what it used.

Example: corn / drip / loam / high / yes → **≈ 33.15 t/ha**.

---

## Regression reports (for interpretation)

The statsmodels scripts give coefficients you can actually read, which the
tree ensembles cannot offer:

- `model/regression_all.py` — full OLS
- `model/regression_no_weather_season.py` — OLS without the redundant columns
- `model/regression_weather_season.py` — OLS on the 18-column dataset, focused on
  weather and season

---

## Jupyter notebook

`model/crop_yield_analysis.ipynb` walks load → cleaning recap → regression → CV →
training → prediction, cell by cell.
`model/crop_yield_analysis_executed.ipynb` is the same notebook with all outputs
already run. Regenerate both with `python model/build_notebook.py`.

---

## Requirements

- Python 3.14
- `pandas`, `numpy`
- `scikit-learn`
- `statsmodels` (the three regression scripts)
- `joblib` (model persistence)
- `nbformat` / `notebook` (Jupyter)

---

## Project layout

```
Crop Yield Model/
├── dataset_io.py                          shared loader (delimiter + path)
│
├── clean_crop_yield_data_mean_15col.py    step 1: clean + impute  -> 247,298 x 15
├── clean_crop_yield_data_mean_18col.py    step 2: same, 18 cols   -> 247,298 x 18
├── remove_weather_season.py               step 3: drop 3 redundant cols
├── encode_categorical_15col.py            step 4: one-hot encode   -> 247,298 x 28
│
├── crop_yield_data_mean_15col.csv         MODELLING DATASET
├── crop_yield_data_mean_18col.csv         for the weather/season regression
├── crop_yield_data_no_weather_season_v2.csv
├── crop_yield_data_encoded_15col.csv      inspection / SAS / Excel only
├── imputation_report_mean_15col.json      audit trail of every cell filled
├── imputation_report_mean_18col.json
│
├── model/
│   ├── cv.py                              4 candidates + 5-fold CV
│   ├── train_model.py                     holdout, select, refit, save
│   ├── model_comparison.py                feature-set comparison
│   ├── yield_predictor.py                 interactive prediction
│   ├── regression_all.py                  OLS, all variables
│   ├── regression_no_weather_season.py    OLS, redundant cols removed
│   ├── regression_weather_season.py       OLS on the 18-column dataset
│   ├── build_notebook.py                  regenerates the notebook
│   ├── crop_yield_analysis.ipynb          narrated notebook
│   ├── crop_yield_analysis_executed.ipynb notebook with outputs
│   └── crop_yield_model.joblib            deployed model bundle
│
└── Drafts/                                everything superseded or archived
```

### What is in `Drafts/`

Nothing there is part of the pipeline. It holds earlier versions kept for
reference: the original proposal-deck builders (`proposal_deck.py`,
`pptx_kit.py`, `deck_part1-3.py`), superseded cleaners, the row-dropping
approach that lost ~11% of the data, and the `V1/` folder of early CSV exports.
>>>>>>> ff3c4cc (Initial commit)
