# Climate-Sensitive Mortality Prediction

An end-to-end machine learning pipeline that identifies **climate-sensitive deaths**
from historical mortality records — supporting an NGO's decisions on how to target
climate-adaptation funding, early-warning systems, and healthcare resources.

## Business Problem

A public-health / climate NGO wants to know which deaths are **climate-sensitive**
(linked to heat, rainfall, or other climate conditions) so it can:

- Target climate-adaptation funding where it will have the most impact,
- Deploy early-warning systems in the right seasons,
- Allocate community health workers and mobile clinics effectively.

We are given historical mortality records with climate and location features,
and asked to build a model that flags a death as climate-sensitive (`1`) or
not (`0`), evaluate it honestly, and translate findings into recommendations.

---

## Dataset
We added the csv files to .gitignore
| File | Purpose |
|---|---|
| `data/Train.csv` | Labelled data (3,146 records after de-duplication) — used to train and evaluate models |
| `data/Test.csv`  | Unlabelled hold-out set — final predictions written to `outputs/submission.csv` |
| `data/data_dictionary.csv` | Column descriptions |

**Target:** `is_climate_sensitive` — binary (1 = climate-sensitive, 0 = not).
**Class balance:** 65.1% positive (2,047) / 34.9% negative (1,099).

**Features used:**

- **Numeric** — `age`, `avg_temperature`, `max_temperature`, `min_temperature`,
  `precipitation`, `latitude`, `longitude`, `temp_range` (engineered), `month` (engineered)
- **Categorical** — `zone`, `gender`, `season` (engineered), `age_group` (engineered),
  `district` (engineered from `location`)

**Deliberately dropped:**

- `ID` — identifier only.
- `deathdate` — raw date; replaced by `month` and `season`.
- `location` — free-text place name; replaced by `district` + coordinates, because
  many Test locations never appear in Train and one-hot-encoding the raw string
  would fail or silently ignore those rows.

---

## Approach

### 1. Exploratory Data Analysis
- Checked shape, dtypes, missing values, duplicates.
- Found **no missing values** and **2 exact duplicate rows** in Train (dropped).
- Plotted target distribution, climate-sensitive rate by zone / gender / month,
  and age / temperature distributions.
- **Key EDA insight:** the climate-sensitive rate dips around **March, September
  and October**, and is higher in the remaining months — a seasonal signal
  worth acting on.

### 2. Cleaning & Feature Engineering
- Removed 2 duplicate rows from Train (Test left untouched — every row needs a prediction).
- Engineered: `month`, `season` (Uganda's bimodal wet/dry seasons), `age_group`
  (clinically meaningful buckets), `temp_range` (max − min temperature), and
  `district` (coarse location parsed from the free-text `location` string).
- All engineered features are produced by a **single `engineer_features()`
  function** applied identically to Train and Test — the same logic runs on both
  sets, which prevents accidental train/test divergence and leakage.

### 3. Preprocessing
- `StandardScaler` for numeric features.
- `OneHotEncoder(handle_unknown="ignore")` for categorical features — essential
  because Test contains districts unseen in Train; those encode as all-zeros
  rather than crashing.
- All transforms live **inside a `Pipeline`**, so nothing leaks from test to train.

### 4. Modelling (simple → complex)
1. **Dummy baseline** — "predict the majority class". Sets the honest floor.
2. **Logistic Regression** — simple, fast, interpretable coefficients.
3. **Decision Tree** — captures non-linear rules; interpretable.
4. **Random Forest** — ensemble of trees; usually stronger and more stable.

Models were evaluated on an **80/20 stratified hold-out set** with
accuracy, precision, recall, F1 and ROC-AUC plus confusion matrices.

### 5. Tuning
- Small `GridSearchCV` (5-fold CV, `scoring="f1"`) on the **Decision Tree**
  (the F1 winner). Grid varied `max_depth`, `min_samples_leaf`, and `criterion`.
- Kept deliberately small: this is a learning exercise, not a competition.

### 6. Interpretation
- Read **feature importances** from the tuned tree to identify which signals
  drive predictions, and cross-checked with a **permutation importance** pass
  (tree importances are biased toward continuous, many-split-point features).

### 7. Prediction
- Refit the tuned model on **all** training data and predicted on `Test.csv`
  → `outputs/submission.csv`.

---

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Dummy baseline (majority) | 0.650 | 0.650 | 1.000 | 0.788 | 0.500 |
| Logistic Regression       | 0.725 | 0.766 | 0.831 | 0.797 | **0.780** |
| **Decision Tree**         | 0.742 | 0.784 | 0.834 | **0.808** | 0.749 |
| Random Forest             | 0.728 | 0.762 | 0.846 | 0.802 | 0.761 |

**Primary metric: F1.** Accuracy is misleading here — the "predict all 1s"
baseline already achieves 0.65. Every real model beats the dummy on F1 and,
especially, ROC-AUC.

**Best model by F1:** Decision Tree (F1 ≈ **0.81**). It was then tuned with
`GridSearchCV`; the tuned scores and confusion matrix are in the notebook.

**Note on ROC-AUC:** Logistic Regression has the highest ROC-AUC (0.780),
meaning it separates the two classes most cleanly overall. If the NGO prioritises
a simple, transparent model, LogReg is a very defensible alternative — it is
~1 F1 point behind the tree but far easier to explain.

---

## Key Findings

The tuned Decision Tree's feature importances are dominated by **one signal**:

| Feature | Importance |
|---|---|
| `age` | 0.820 |
| `age_group` = Young child (1–4) | 0.060 |
| `precipitation` | 0.039 |
| `gender` = Male | 0.032 |
| `min_temperature` | 0.021 |
| `longitude` | 0.009 |
| `temp_range` | 0.009 |
| `latitude` | 0.009 |
| all `district` dummies | 0.000 |

Three honest conclusions follow:

1. **The model is largely an age rule.** `age` accounts for ~82% of the tree's
   splits, and `age_group_Young child (1–4)` adds ~6% — but these describe the
   *same underlying signal* (one is a binned copy of the other), so they are one
   finding, not two. Age is by far the most influential predictor.
2. **Climate variables form a real but modest secondary signal.** `precipitation`
   (0.039), `min_temperature` (0.021) and `temp_range` (0.009) together explain
   roughly 7% of splits. Precipitation being the strongest of these is consistent
   with the seasonal pattern seen in EDA (rainfall-driven disease seasons).
3. **Location contributes almost nothing to this model.** `latitude`/`longitude`
   are ~0.01 each and every `district` dummy is 0.000. This does *not* prove
   geography is irrelevant — sparse one-hot districts are penalised by tree
   importance — but it means the model offers **no district-level targeting
   signal**, and should not be used for that purpose.

---

## Recommendations for the NGO

1. **Use the model as an age-aware screening tool.** At ~0.81 F1 it reliably
   flags the demographic group at highest risk and uses precipitation and
   seasonality as secondary signals. It can pre-flag records likely to be
   climate-sensitive, letting staff prioritise case review rather than
   triaging every record manually.
2. **Plan seasonal campaigns.** The EDA showed lower climate-sensitive rates
   around March, September and October — schedule early-warning messaging,
   community health-worker deployment and mobile clinics accordingly.
3. **Prioritise by demographic, not by district.** Age dominates the model, so
   age-specific interventions (e.g. heat-adaptation and water-safety support
   for infants and young children) are the best-supported use of the model.
   District-level targeting is **not** supported by these results.
4. **Prefer transparency where stakes are high.** The tree wins on F1 by a
   narrow margin, but Logistic Regression is ~1 point behind and much easier
   to explain. A sensible strategy: use the tree for scoring, and LogReg
   coefficients when communicating *why*.

Authors
saintnoble (Joshua Prosper) and elonmoreh (Ola Victor)
