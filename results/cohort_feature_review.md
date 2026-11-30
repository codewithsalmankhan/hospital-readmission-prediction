# Cohort and feature review

## Cohort

I removed encounters with discharge codes 11, 19, 20 and 21 (the patient died) and 13 and 14 (hospice), using `data/IDS_mapping.csv`. That is 2,423 encounters. None of the expired encounters are labelled as readmitted within 30 days, but 43 hospice encounters are (19 of 399 with code 13 and 24 of 372 with code 14; code 21 does not occur). Hospice patients can still be readmitted, so excluding them is a choice, not a data fix. I checked it with `src/sensitivity_analysis.py`: adding hospice encounters to training changed cross-validation ROC-AUC by less than 0.001. That check does not tell us how the model works for hospice patients.

The target is the recorded `<30` value; `>30` and `NO` are 0. Repeat visits are kept, and patients (not rows) are split between the development and test sets, so frequent patients count more in the metrics.

## Split

The holdout from my project update was already inspected, so it is not the test set. The new test set is 20% of the patients from the update's training part (GroupShuffleSplit, random_state = 42). Everything else, including the old holdout, is development data. All EDA, tuning and threshold choices use only the development data, and the test set is scored once. An earlier exploratory run of the code used the new test patients in cross-validation, but no choice was based on their test scores.

## Feature timing (leakage check)

The prediction point is discharge.

- Demographics and admission type are known at admission. Race reflects social factors, not biology.
- Days in hospital, lab and procedure counts, number of medications, diagnoses, medication changes and diabetes medication are known by discharge. They would not work for a prediction at admission. Diagnosis codes may be finalized after discharge; I could not check this in the dataset.
- Outpatient, emergency and inpatient visit counts cover the year before the encounter. The engineered total is their sum.
- Diagnosis groups and flags are broad ICD-9 groupings, not a validated comorbidity score. The medications-changed count comes from the 23 medication columns.
- Encounter and patient IDs, the outcome and the discharge code are not model inputs. The discharge code is only used to define the cohort.
- Weight, A1C, maximum glucose, medical specialty and payer code are not inputs. For the lab fields, missing usually means the test was not done.

This is a review of timing, not proof that there is no leakage. Using the model in practice would need the real timestamps.
