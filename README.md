# Predicting Hospital Readmission

My CS 746 course project. I predict whether a patient with diabetes will be readmitted within 30 days, using the UCI Diabetes 130-US Hospitals dataset, and I test whether engineered features from diagnosis codes, medications and prior visits do better than the raw fields.

## Setup

1. Download the dataset from https://doi.org/10.24432/C5230J and put `diabetic_data.csv` and `IDS_mapping.csv` in `data/`.
2. Create a Python environment and run `pip install -r requirements.txt`. I used Python 3.9.6, pandas 2.3.3 and scikit-learn 1.6.1.

## How to rerun everything

Run these from the project folder, in this order:

| Step | Command | What it writes |
|---|---|---|
| 1 | `python src/baseline.py` | The baseline from my project update (`results/baseline.json`) |
| 2 | `python src/final_experiments.py` | Cohort audit, the new split, tuning, test results and bootstrap intervals (`results/final_experiments.json`, `results/split_indices.npz`, prediction files). About 5 minutes. |
| 3 | `python src/analyze_results.py` | EDA on the development data and all figures (`results/eda_audit.json`, `results/calibration_summary.json`, `results/figures/`) |
| 4 | `python src/sensitivity_analysis.py` | Hospice sensitivity check (`results/sensitivity_analysis.json`) |
| 5 | `python src/feature_importance.py` | Permutation importance (`results/feature_importance.json`) |
| 6 | `python src/svm_timing.py` | Kernel SVM timing test (`results/svm_timing.json`) |
| 7 | `python scripts/create_final_report.py` | The final report as PDF and Word, with every number read from `results/` |

All random seeds are 42.

## What the code does

- **Cohort.** I drop encounters where the patient died (discharge codes 11, 19, 20, 21) or went to hospice (13, 14). That leaves 99,343 encounters from 69,990 patients.
- **Split.** I had already looked at the holdout from my project update, so it is not the test set. The new test set is 20% of the patients from the update's training part. Everything else is development data. No patient is in both.
- **Models.** Logistic regression, linear SVM, random forest and histogram gradient boosting, each on raw and engineered features. I tune them with 5-fold GroupKFold on the development data, pick the threshold from out-of-fold predictions, and score the test set once.
- **Preprocessing** (median filling, scaling, encoding) is fitted inside each training fold.

My notes on the cohort and on when each feature is known are in `results/cohort_feature_review.md`.

## Main result

The engineered random forest reached a test ROC-AUC of 0.652 (95% CI 0.636 to 0.667), compared with 0.643 for the update baseline. Engineered features helped every model in every fold, but only by about 0.003 to 0.007 ROC-AUC.

## Limitations

The data is from 1999–2008 and only from US hospitals. Results are per encounter, so frequent patients count more. I did not check results by race, age or gender. These models are not ready for clinical use.
