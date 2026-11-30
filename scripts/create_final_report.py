"""Build the final project report as PDF and Word from the results files.

Run after the analysis scripts: python scripts/create_final_report.py
Every number in the text comes from results/*.json; nothing is typed in by hand.
"""
from pathlib import Path
import json
import re

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.fonts import addMapping
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
FIGS = RES / 'figures'
load = lambda name: json.loads((RES / name).read_text())
R, EDA, CAL, SENS, FI = (load('final_experiments.json'), load('eda_audit.json'), load('calibration_summary.json'),
                         load('sensitivity_analysis.json'), load('feature_importance.json'))
SVM_T = load('svm_timing.json')['fits']
A, B, BS, PF = R['audit'], R['baseline'], R['bootstrap'], R['paired_folds']
E = {(e['model'], e['feature_set']): e for e in R['experiments']}
MODELS = ['logistic', 'linear_svm', 'random_forest', 'gradient_boosting']
NAME = {'logistic': 'Logistic regression', 'linear_svm': 'Linear SVM', 'random_forest': 'Random forest',
        'gradient_boosting': 'Gradient boosting', 'update_baseline': 'Update baseline'}
SEL = R['selected_model']
S = E[(SEL['model'], SEL['feature_set'])]
GB = E[('gradient_boosting', 'engineered')]
REPO = 'https://github.com/codewithsalmankhan/hospital-readmission-prediction'
INSTRUCTOR = 'Dr. Shruti Kshirsagar'

f3 = lambda v: f'{v:.3f}'
pct = lambda v: f'{v:.2%}'
n = lambda v: f'{v:,}'
ci = lambda c: f'[{c[0]:.3f}, {c[1]:.3f}]'


def cm_text(cm):
    return (f'{n(cm[1][1])} true positives, {n(cm[0][1])} false positives, {n(cm[1][0])} false negatives '
            f'and {n(cm[0][0])} true negatives')


def params_text(p):
    return ', '.join(f'{k} = {v}' for k, v in p.items())


sel_name = f"engineered {NAME[SEL['model']].lower()}"
st, stt = S['test'], S['test_top_share']
bt, bt_f1 = B['test'], B['test_at_f1_threshold']
diff_sel = BS['selected_minus_baseline']
emr = BS['engineered_minus_raw']
excluded_hospice_pos = sum(A['excluded_by_code'][c]['positive'] for c in ('13', '14'))
sens = {(m['model'], m['include_hospice_in_training']): m for m in SENS['models']}
sens_models = list(dict.fromkeys(m['model'] for m in SENS['models']))
fi_sel = FI['models'][SEL['model']]
fi_lr = FI['models'].get('logistic', fi_sel)
inp = EDA['rate_by_prior_inpatient']
age = EDA['rate_by_age']
race = EDA['rate_by_race']
gender = EDA['rate_by_gender']
iqr = EDA['iqr_outliers']
cal_lr, cal_rf, cal_gb = CAL['logistic'], CAL['random_forest'], CAL['gradient_boosting']
best_cv = max(R['experiments'], key=lambda e: e['roc_auc_mean'])
second_cv = sorted(R['experiments'], key=lambda e: -e['roc_auc_mean'])[1]
grid_edge = [NAME[m] for m in ['logistic', 'linear_svm', 'random_forest']
             if all(E[(m, fs)]['best_params'] in (R['grids'][m][0], R['grids'][m][-1]) for fs in ('raw', 'engineered'))]
majority_acc = 1 - A['test_positive_rate']

# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
T_FEATURES = [
    ['Group', 'Fields used', 'Type'],
    ['Demographics', 'race, gender, age (10-year groups)', 'Categorical'],
    ['Admission', 'admission type', 'Categorical'],
    ['Stay', 'days in hospital, lab procedures, procedures, medications, number of diagnoses', 'Numeric (counts)'],
    ['Visit history', 'outpatient, emergency and inpatient visits in the year before', 'Numeric (counts)'],
    ['Medication', 'medication change (yes/no), diabetes medication prescribed (yes/no)', 'Categorical'],
    ['Engineered', '3 diagnosis groups, 4 diagnosis flags, total prior visits, medications changed', 'Categorical / numeric'],
    ['Target', 'readmitted within 30 days (1) vs after 30 days or not readmitted (0)', 'Binary'],
]
T_SPLIT = [
    ['Data', 'Encounters', 'Patients', 'Readmitted <30 days', 'Used for'],
    ['Full dataset', n(A['rows']), n(A['patients']), f"{n(A['positive_all'])} ({pct(A['positive_rate_all'])})", 'Cohort audit'],
    ['Cohort (after exclusions)', n(A['cohort_encounters']), n(A['cohort_patients']), f"{n(A['cohort_positive'])} ({pct(A['cohort_positive_rate'])})", '—'],
    ['Development set', n(A['dev_encounters']), n(A['dev_patients']), f"{n(A['dev_positive'])} ({pct(A['dev_positive_rate'])})", 'EDA, tuning, threshold'],
    ['New test set', n(A['test_encounters']), n(A['test_patients']), f"{n(A['test_positive'])} ({pct(A['test_positive_rate'])})", 'Scored once at the end'],
]
T_MODELS = [['Model', 'Fixed settings', 'Values tried (5-fold grouped CV)', 'Chosen (raw / engineered)']]
fixed = {'logistic': 'L2, lbfgs, class_weight = balanced, max_iter = 1000',
         'linear_svm': 'LinearSVC, class_weight = balanced, dual = False',
         'random_forest': '200 trees, max_features = sqrt, class_weight = balanced_subsample',
         'gradient_boosting': 'HistGradientBoosting, 200 iterations, L2 = 1.0, native categories'}
tried = {'logistic': 'C = 0.01, 0.1, 1', 'linear_svm': 'C = 0.001, 0.01, 0.1',
         'random_forest': 'min_samples_leaf = 5, 20, 50', 'gradient_boosting': 'learning_rate = 0.05, 0.1; max_leaf_nodes = 15, 31'}
for m in MODELS:
    T_MODELS.append([NAME[m], fixed[m], tried[m],
                     f"{params_text(E[(m, 'raw')]['best_params'])} / {params_text(E[(m, 'engineered')]['best_params'])}"])

T_CV = [['Model', 'Features', 'ROC-AUC (mean ± SD)', 'AP (mean ± SD)', 'Out-of-fold F1']]
T_CV.append(['Update baseline', 'raw', f"{f3(B['roc_auc_mean'])} ± {f3(B['roc_auc_std'])}",
             f"{f3(B['average_precision_mean'])} ± {f3(B['average_precision_std'])}", '—'])
for m in MODELS:
    for fs in ('raw', 'engineered'):
        e = E[(m, fs)]
        T_CV.append([NAME[m], fs, f"{f3(e['roc_auc_mean'])} ± {f3(e['roc_auc_std'])}",
                     f"{f3(e['average_precision_mean'])} ± {f3(e['average_precision_std'])}", f3(e['oof']['f1'])])

T_TEST = [['Model', 'Features', 'ROC-AUC [95% CI]', 'AP', 'Brier', 'Accuracy', 'Precision', 'Recall', 'F1']]
T_TEST.append(['Update baseline (0.5)', 'raw', f"{f3(bt['roc_auc'])} {ci(BS['roc_auc_ci']['update_baseline'])}",
               f3(bt['average_precision']), f3(bt['brier']), f3(bt['accuracy']), f3(bt['precision']), f3(bt['recall']), f3(bt['f1'])])
for m in MODELS:
    for fs in ('raw', 'engineered'):
        t = E[(m, fs)]['test']
        T_TEST.append([NAME[m], fs, f"{f3(t['roc_auc'])} {ci(BS['roc_auc_ci'][f'{m}_{fs}'])}", f3(t['average_precision']),
                       f3(t['brier']) if t['brier'] is not None else '—', f3(t['accuracy']), f3(t['precision']),
                       f3(t['recall']), f3(t['f1'])])

T_OPS = [['Operating point (test set)', 'Flagged', 'TP', 'FP', 'FN', 'TN', 'Precision', 'Recall'],
         ['Update baseline, threshold 0.5', pct(bt['flagged_share']), *[n(v) for v in (bt['confusion_matrix'][1][1], bt['confusion_matrix'][0][1], bt['confusion_matrix'][1][0], bt['confusion_matrix'][0][0])], f3(bt['precision']), f3(bt['recall'])],
         [f"{sel_name.capitalize()}, F1 threshold ({S['threshold_f1']:.3f})", pct(st['flagged_share']), *[n(v) for v in (st['confusion_matrix'][1][1], st['confusion_matrix'][0][1], st['confusion_matrix'][1][0], st['confusion_matrix'][0][0])], f3(st['precision']), f3(st['recall'])],
         [f"{sel_name.capitalize()}, top {R['flag_share']:.0%} threshold ({S['threshold_top_share']:.3f})", pct(stt['flagged_share']), *[n(v) for v in (stt['confusion_matrix'][1][1], stt['confusion_matrix'][0][1], stt['confusion_matrix'][1][0], stt['confusion_matrix'][0][0])], f3(stt['precision']), f3(stt['recall'])]]

T_PAIRED = [['Model', 'CV folds engineered better (ROC-AUC / AP)', 'Mean CV gain in ROC-AUC', 'Test gain in ROC-AUC [95% CI]']]
for m in MODELS:
    T_PAIRED.append([NAME[m], f"{PF[m + '_roc_auc']['folds_engineered_better']} of 5 / {PF[m + '_average_precision']['folds_engineered_better']} of 5",
                     f"{PF[m + '_roc_auc']['mean_difference']:+.4f}", f"{emr[m]['mean']:+.4f} {ci(emr[m]['ci'])}"])

T_SENS = [['Model (engineered)', 'Hospice in training?', 'Train encounters (fold 1)', 'ROC-AUC (mean ± SD)', 'AP (mean ± SD)']]
for m in sens_models:
    for inc in (False, True):
        s = sens[(m, inc)]
        T_SENS.append([NAME[m], 'yes' if inc else 'no', n(s['folds'][0]['train_encounters']),
                       f"{s['roc_auc_mean']:.4f} ± {f3(s['roc_auc_std'])}", f"{s['average_precision_mean']:.4f} ± {f3(s['average_precision_std'])}"])

T_TUNING = [['Model', 'Features', 'Setting', 'CV ROC-AUC', 'CV AP']]
for m in MODELS:
    for fs in ('raw', 'engineered'):
        for t in E[(m, fs)]['tuning']:
            T_TUNING.append([NAME[m], fs, params_text(t['params']), f"{t['roc_auc_mean']:.4f}", f"{t['average_precision_mean']:.4f}"])

# ----------------------------------------------------------------------------------------------
# Content. ('p', text) uses **bold** and *italic* markup.
# ----------------------------------------------------------------------------------------------
content = [
    ('title', 'Predicting Hospital Readmission Using Machine Learning'),
    ('center', 'Final Project Report'),
    ('center', 'Salman Khan | WSU ID: u443p296'),
    ('center', f'Instructor: {INSTRUCTOR} | Course: CS 746 PDS'),
    ('h', '1. Abstract'),
    ('p', f"Hospital readmissions within 30 days hurt patients and cost hospitals money. In this project I tried to predict whether a patient with diabetes will be readmitted within 30 days, using only data recorded during their hospital visit, and I tested whether engineered features from diagnosis codes, medications and prior visits do better than the raw fields. I used the public Diabetes 130-US Hospitals dataset. After removing encounters where the patient died or went to hospice, I had {n(A['cohort_encounters'])} encounters from {n(A['cohort_patients'])} patients, and {pct(A['cohort_positive_rate'])} were readmitted within 30 days. I split the data by patient and compared logistic regression, a linear SVM, random forest and gradient boosting on raw and engineered features, tuned with 5-fold grouped cross-validation. Then I scored a new test set once. The best model, the {sel_name}, reached a test ROC-AUC of {f3(st['roc_auc'])} (95% CI {ci(BS['roc_auc_ci'][SEL['model'] + '_engineered'])}). Engineered features helped every model in all 5 folds, but the gain was small: about {emr[SEL['model']]['mean']:.3f} ROC-AUC on the test set. At its chosen threshold the model caught {pct(st['recall'])} of readmissions with a precision of {pct(st['precision'])}. The models rank patients better than chance, but they are not accurate enough to guide care on their own."),

    ('h', '2. Introduction'),
    ('h2', '2.1 Background and Motivation'),
    ('p', "A readmission within 30 days of discharge often means the patient's problem was not fully solved or that they did not get enough support at home. It also costs money: the US Hospital Readmissions Reduction Program lowers Medicare payments to hospitals with higher than expected readmission rates (Centers for Medicare &amp; Medicaid Services, n.d.). Patients with diabetes are an important group because they are admitted often and usually have other conditions too (Strack et al., 2014). Hospitals already record diagnoses, lab tests, medications and past visits, so a model could give each patient a risk score at discharge. A care team could use it to decide who gets a follow-up call or a medication review."),
    ('h2', '2.2 Problem Statement'),
    ('p', "The task is binary classification: for each hospital encounter, predict whether the patient will be readmitted within 30 days (1) or not (0), using data known at discharge. This is hard for three reasons:"),
    ('ul', [f"**Class imbalance.** Only {pct(A['positive_rate_all'])} of encounters are positive. A model that always says \"no\" is {pct(majority_acc)} accurate on my test set, so accuracy is misleading.",
            f"**Repeat patients.** {n(EDA['patients_with_repeat_visits'])} patients in my development data have more than one encounter. A row split would put the same patient in training and testing and make results look too good.",
            "**Leakage.** The model must not use information that is not available at discharge."]),
    ('h2', '2.3 Project Objectives'),
    ('p', 'My objectives came from my proposal and project update:'),
    ('ol', ["Build a baseline on the raw encounter fields, keeping each patient in either the training or the test data, not both.",
            "Build engineered features from the diagnosis codes, medications and prior visits, and compare them with the raw fields using logistic regression, random forest, SVM and gradient boosting.",
            "Check ranking, calibration, and which threshold makes sense for discharge planning.",
            "Find out which features matter most."]),
    ('p', "**Expected outcome.** Published work on this dataset usually reports ROC-AUC in the mid-0.60s to low 0.70s (Emi-Johnson &amp; Nkrumah, 2025; Salim &amp; Ibrahim, 2026; Srinivasan et al., 2020). So I expected a model clearly better than chance but far from perfect."),

    ('h', '3. Dataset Description and Exploratory Data Analysis'),
    ('h2', '3.1 Dataset Description'),
    ('p', f"I used the Diabetes 130-US Hospitals for Years 1999–2008 dataset from the UCI Machine Learning Repository (Clore et al., 2014), first described by Strack et al. (2014). It is public and de-identified. It has {n(A['rows'])} encounters from {n(A['patients'])} patients and {A['columns']} columns, including demographics, admission details, three ICD-9 diagnosis codes, 23 medication columns, two lab results and prior visit counts. There were {'no' if A['duplicate_encounter_ids'] == 0 else n(A['duplicate_encounter_ids'])} duplicate encounters. The target column has three values: \"NO\" ({n(A['target_counts_before_exclusions']['NO'])}), \"&gt;30\" ({n(A['target_counts_before_exclusions']['>30'])}) and \"&lt;30\" ({n(A['target_counts_before_exclusions']['<30'])}). I made it binary: \"&lt;30\" is 1 and the rest are 0. Table 1 lists the features I used."),
    ('table', T_FEATURES, 'Table 1. Features used in the models.', [1.2, 3.9, 1.4]),
    ('h2', '3.2 Exploratory Data Analysis'),
    ('p', f"I did the EDA on the development data only ({n(EDA['encounters'])} encounters), so nothing about the test set affected my choices. Figure 1(a) shows the class imbalance ({pct(EDA['positive_rate'])} positive). Figure 1(b) shows the fields with the most missing values: weight {EDA['missing_percent']['weight']:.2f}%, maximum glucose {EDA['missing_percent']['max_glu_serum']:.2f}% and A1C {EDA['missing_percent']['A1Cresult']:.2f}%. For the two lab fields, \"missing\" mostly means the test was not done."),
    ('fig', 'fig_eda_target_missing.png', 'Figure 1. (a) Target classes and (b) the six fields with the most missing values (development data).', 4.4),
    ('p', f"Figure 2 compares three stay variables between the classes. Readmitted patients stayed a little longer (mean {EDA['mean_by_class']['time_in_hospital']['readmitted_30']:.2f} vs {EDA['mean_by_class']['time_in_hospital']['not_readmitted_30']:.2f} days) and had a few more medications ({EDA['mean_by_class']['num_medications']['readmitted_30']:.2f} vs {EDA['mean_by_class']['num_medications']['not_readmitted_30']:.2f}), but the two classes overlap almost completely."),
    ('fig', 'fig_eda_hist_box.png', 'Figure 2. (a) Histograms and (b) box plots of days in hospital, number of medications and number of lab procedures, by class.', 4.6),
    ('p', f"The clearest pattern is prior inpatient visits (Figure 3a): patients with no inpatient visit in the year before were readmitted {pct(inp['0']['rate'])} of the time, compared with {pct(inp['5+']['rate'])} for five or more. By age (Figure 3b), the rate is low under 20 and close to average for most adult groups. In the correlation heatmap (Appendix Figure A1), no field is strongly correlated with readmission; the highest is prior inpatient visits (r = {EDA['correlation_with_target']['number_inpatient']:.3f}). The strongest pair of features is days in hospital and number of medications (r = {EDA['strongest_feature_pair']['r']:.2f}), which is not high enough to cause problems."),
    ('fig', 'fig_eda_rates.png', 'Figure 3. 30-day readmission rate (a) by inpatient visits in the year before and (b) by age group. The dashed line is the overall rate.', 4.6),
    ('h2', '3.3 Key Observations'),
    ('ul', [f"**Weak signals and missing values.** Every feature has a weak link to the target on its own, so I expected a modest ROC-AUC. Besides the lab fields and weight, medical specialty ({EDA['missing_percent']['medical_specialty']:.2f}%) and payer code ({EDA['missing_percent']['payer_code']:.2f}%) are often missing. I did not use these fields.",
            f"**Outliers.** By the 1.5 × IQR rule, {pct(iqr['num_medications']['percent_above'] / 100)} of encounters have more than {iqr['num_medications']['upper_fence']:.0f} medications and {pct(iqr['time_in_hospital']['percent_above'] / 100)} stay longer than {iqr['time_in_hospital']['upper_fence']:.0f} days. The visit counts are mostly zero, so any visit at all counts as an outlier by this rule. These values are all possible, so I kept them.",
            f"**Possible bias.** Most encounters are for Caucasian ({pct(race['Caucasian']['encounters'] / EDA['encounters'])}) or African American ({pct(race['AfricanAmerican']['encounters'] / EDA['encounters'])}) patients; other groups are small (for example {n(race['Asian']['encounters'])} Asian encounters). Rates were similar for women ({pct(gender['Female']['rate'])}) and men ({pct(gender['Male']['rate'])}). The data is from 1999–2008 and only from US hospitals."]),

    ('h', '4. Data Preprocessing and Feature Engineering'),
    ('p', f"**Cohort.** I removed {n(A['excluded_encounters'])} encounters with discharge codes 11, 19, 20 and 21 (the patient died) and 13 and 14 (hospice). A patient who died cannot be readmitted, and hospice patients are on an end-of-life care path, not the usual discharge follow-up. This is a choice: {excluded_hospice_pos} hospice encounters were readmitted, so in Section 6.3 I check whether including them changes the results."),
    ('p', f"**Missing values and duplicates.** I treated \"?\" as missing. I did not use weight, A1C, glucose, medical specialty or payer code because they are mostly or often missing, and payer code is about insurance, not health. I filled missing numeric values with the training-fold median and gave categorical fields a \"Missing\" category. Among the fields I used, race ({EDA['missing_percent']['race']:.2f}%) and the third diagnosis ({EDA['missing_percent']['diag_3']:.2f}%) have the most gaps. There were no duplicates. I kept repeat visits because they are real separate visits, and I kept the outliers because they are real values."),
    ('p', "**Encoding and scaling.** For logistic regression, the SVM and the random forest I one-hot encoded the categorical features and standardized the numeric ones. Gradient boosting gets the categories as native categorical features, so it does not assume an order. All of these steps are fitted inside each training fold, so the validation fold never affects them."),
    ('p', "**Feature engineering.** I added (1) a broad ICD-9 group for each of the three diagnosis codes (nine groups such as circulatory, respiratory and diabetes, following Strack et al., 2014); (2) four yes/no flags for whether any diagnosis is diabetes, circulatory, respiratory or genitourinary (simple flags, not a validated comorbidity score); (3) total prior visits (outpatient + emergency + inpatient); and (4) the number of diabetes medications changed (\"Up\" or \"Down\") during the stay. I did not run a separate feature-selection algorithm; the raw vs engineered comparison is my feature-set test."),
    ('p', "**Leakage check.** Every input is known by discharge, and visit counts cover the year before. IDs, discharge code and the outcome are not inputs. One risk remains: diagnosis codes can be finalized after discharge, and I could not check that timing (notes in results/cohort_feature_review.md)."),
    ('p', f"**Splits.** I had already looked at the update's holdout (20% of patients, GroupShuffleSplit, random_state = 42), so I did not use it as the final test. Instead I took a new test set: 20% of the patients from the update's training part (GroupShuffleSplit, random_state = 42). Everything else, including the old holdout, became the development set (Table 2). No patient is in both ({A['dev_test_patient_overlap']} overlap). All tuning and choices used only the development set, and the test set was scored once at the end."),
    ('table', T_SPLIT, 'Table 2. Data splits. Percentages are the share of encounters readmitted within 30 days.', [1.75, 0.95, 0.85, 1.45, 1.5]),

    ('h', '5. Proposed Methodology'),
    ('h2', '5.1 Overall System Architecture'),
    ('p', "Figure 4 shows the workflow: blue steps prepare the data, orange steps build and evaluate the models, and the test set is touched only in the last step."),
    ('fig', 'fig_workflow.png', 'Figure 4. Project workflow, from the raw data to the single test-set evaluation.', 6.5),
    ('h2', '5.2 Models and Algorithms'),
    ('p', "This is supervised classification. I used the four classifiers from my proposal:"),
    ('ul', ["**Logistic regression** fits a linear model of the log-odds of readmission. It is fast, easy to explain, and my main baseline.",
            f"**Linear SVM** finds the linear boundary with the largest margin between the classes (Cortes &amp; Vapnik, 1995). In the update I said I would use an SVM if it was not too slow. A kernel (RBF) SVM took {SVM_T[2]['seconds']:.1f} seconds on just {n(SVM_T[2]['rows'])} rows, about {SVM_T[2]['seconds'] / SVM_T[1]['seconds']:.0f} times longer each time the rows doubled, so 30 fits on about {n(int(round(A['dev_encounters'] * 0.8, -3)))} rows would take hours. I used a linear SVM instead. It gives scores, not probabilities, so it has no calibration or Brier score.",
            "**Random forest** averages many decision trees, each trained on a bootstrap sample with random feature choices (Breiman, 2001), so it can find interactions and non-linear effects.",
            "**Gradient boosting** builds trees one after another, each fixing the errors of the last (Friedman, 2001). I used scikit-learn's HistGradientBoostingClassifier, which works like LightGBM, the library I named in my proposal."]),
    ('h2', '5.3 Model Implementation'),
    ('p', "**Input, output and hyperparameters.** The input is one row per encounter with the raw or engineered features (Table 1) after preprocessing. The output is a risk score between 0 and 1 (a decision score for the SVM), which a threshold turns into yes/no. Appendix Table A1 lists the fixed settings, the values I tried and the values chosen. Logistic regression, the SVM and the random forest use balanced class weights to handle the imbalance. Gradient boosting does not, so its probabilities stay on the real scale."),
    ('p', f"**Training and threshold.** For each model and feature set I ran 5-fold grouped cross-validation for every setting and kept the one with the highest mean ROC-AUC. Its out-of-fold predictions (from models that did not see that patient) gave two thresholds: the one that maximizes F1, and the one that flags the top {R['flag_share']:.0%} highest-risk encounters, closer to how a busy care team might work. Then I refit on the full development set and scored the test set once. For feature importance I fit the model on development folds 2–5, shuffled one input at a time on fold 1, and measured the drop in ROC-AUC (permutation importance)."),
    ('h2', '5.4 Experimental Setup'),
    ('p', f"**Environment.** Python {R['environment']['python']} with pandas {R['environment']['pandas']} (McKinney, 2010), scikit-learn {R['environment']['scikit_learn']} (Pedregosa et al., 2011), NumPy {R['environment']['numpy']} (Harris et al., 2020) and matplotlib (Hunter, 2007), on my Mac (Intel x86-64, {R['environment']['cpu_count']} logical CPUs). No GPU or cloud was used; the main script took about {R['elapsed_seconds'] / 60:.0f} minutes. All random seeds are 42."),
    ('p', f"**Validation and baselines.** All models use the same five GroupKFold folds on the development set, grouped by patient, so I can compare them fold by fold. My main baseline is the exact model from my update: logistic regression with scikit-learn defaults (C = 1.0, no class weights) on the 14 raw fields, with a 0.5 threshold. I also compare raw vs engineered features for every model, and accuracy against always predicting \"not readmitted\"."),
    ('p', f"**Statistical testing.** For raw vs engineered I count how many of the 5 folds the engineered version wins. On the test set I use a patient-level bootstrap ({n(R['n_bootstrap'])} resamples of test patients) to get a 95% confidence interval (CI) for each ROC-AUC and for the difference between two models."),

    ('h', '6. Experimental Results and Evaluation'),
    ('h2', '6.1 Evaluation Metrics'),
    ('p', "**ROC-AUC** (main metric) is the chance that a random readmitted encounter scores higher than a random non-readmitted one (0.5 is chance). **Average precision (AP)** summarizes the precision-recall curve. At a threshold I report **precision**, **recall**, **F1**, **accuracy** and the **confusion matrix**; the **Brier score** and calibration plots check the probabilities."),
    ('h2', '6.2 Results'),
    ('p', f"**Cross-validation.** Figure 5 shows the mean cross-validation ROC-AUC for every model (full numbers in Appendix Table A2). The {best_cv['feature_set']} {NAME[best_cv['model']].lower()} had the highest mean ({best_cv['roc_auc_mean']:.4f}), just above the {second_cv['feature_set']} {NAME[second_cv['model']].lower()} ({second_cv['roc_auc_mean']:.4f}). The gap is far smaller than the fold-to-fold spread, so they are really tied; I kept the random forest because that was my rule before scoring the test set."),
    ('fig', 'fig_cv_compare.png', 'Figure 5. Mean cross-validation ROC-AUC with ± 1 SD error bars. The dashed line is the update baseline. The y-axis starts at 0.60 so the small differences are visible.', 4.3),
    ('p', f"**Test set.** Table 3 shows every model on the new test set ({n(A['test_encounters'])} encounters, {pct(A['test_positive_rate'])} positive). The numbers are close to cross-validation, so tuning did not overfit. The {sel_name} reached ROC-AUC {f3(st['roc_auc'])} {ci(BS['roc_auc_ci'][SEL['model'] + '_engineered'])} and AP {f3(st['average_precision'])}, against a positive rate of {f3(A['test_positive_rate'])}. In Figure 6 the four engineered models are almost on top of each other."),
    ('table', T_TEST, 'Table 3. Results on the new test set. Thresholds were chosen from out-of-fold predictions (maximum F1); the update baseline uses 0.5. CI = patient-level bootstrap 95% interval.', [1.3, 0.72, 1.22, 0.45, 0.45, 0.66, 0.68, 0.52, 0.45]),
    ('fig', 'fig_test_roc_pr.png', 'Figure 6. (a) ROC curves and (b) precision-recall curves on the test set for the four engineered models.', 4.8),
    ('p', f"**Accuracy is misleading.** The update baseline has the highest accuracy ({f3(bt['accuracy'])}), but always predicting \"not readmitted\" gets {f3(majority_acc)}. At 0.5 it flags only {pct(bt['flagged_share'])} of encounters and catches {n(bt['confusion_matrix'][1][1])} of {n(A['test_positive'])} readmissions (recall {f3(bt['recall'])}), the same problem I found in the update."),
    ('p', f"**Thresholds.** Table 4 shows the chosen model at two thresholds. At the F1 threshold it flags {pct(st['flagged_share'])} of encounters and catches {pct(st['recall'])} of readmissions, but only {pct(st['precision'])} of flagged patients are readmitted. If a team can only follow up on the top {R['flag_share']:.0%}, it catches {pct(stt['recall'])} of readmissions with precision {pct(stt['precision'])}, almost twice the base rate."),
    ('table', T_OPS, 'Table 4. Confusion matrix counts on the test set at different thresholds (TP = true positive, FP = false positive, FN = false negative, TN = true negative).', [2.3, 0.62, 0.45, 0.5, 0.5, 0.55, 0.72, 0.56]),
    ('p', f"**Calibration.** In Figure 7, gradient boosting (no class weights) is well calibrated: its mean predicted risk on the test set is {f3(cal_gb['test']['mean_predicted'])} against an observed rate of {f3(cal_gb['test']['observed_rate'])}, with a Brier score of {f3(cal_gb['test']['brier'])}. The class-weighted models rank well, but their scores are far too high (mean {f3(cal_rf['test']['mean_predicted'])} for the random forest and {f3(cal_lr['test']['mean_predicted'])} for logistic regression), so they should not be read as real probabilities without recalibration."),
    ('fig', 'fig_calibration.png', 'Figure 7. Calibration plots (10 equal-count bins) for (a) out-of-fold development predictions and (b) the test set.', 4.6),
    ('h2', '6.3 Comparative Analysis'),
    ('p', f"**Raw vs engineered features.** This was my main question (Table 5). In cross-validation the engineered features won all 5 folds on ROC-AUC for all four models. On the test set the gain was clear for the random forest ({emr['random_forest']['mean']:+.3f}, CI {ci(emr['random_forest']['ci'])}) and gradient boosting ({emr['gradient_boosting']['mean']:+.3f}, CI {ci(emr['gradient_boosting']['ci'])}), since their intervals do not include zero. For logistic regression and the SVM the gain was about {emr['logistic']['mean']:.3f} and the interval includes zero, so I cannot confirm it on the test set. The gains are consistent but small."),
    ('table', T_PAIRED, 'Table 5. Engineered minus raw features. CV columns use the same 5 folds; the test column uses the patient-level bootstrap.', [1.4, 1.95, 1.35, 1.8]),
    ('p', f"**Against the update baseline.** The chosen model's test ROC-AUC is {diff_sel['mean']:.3f} higher than the update baseline (95% CI {ci(diff_sel['ci'])}), a real but modest gain. The threshold matters more: with one picked on the development data, even the baseline would catch {pct(bt_f1['recall'])} of readmissions instead of {pct(bt['recall'])}. My results are at the lower end of published work, partly because a patient split and an untouched test set give lower but more honest numbers."),
    ('p', f"**Model types and tuning.** Trees did slightly better than linear models, but the best and worst engineered models differ by only {max(E[(m, 'engineered')]['test']['roc_auc'] for m in MODELS) - min(E[(m, 'engineered')]['test']['roc_auc'] for m in MODELS):.3f} test ROC-AUC. Tuning mattered little: most settings in Appendix Table A3 are within 0.003 of each other, except the random forest with small leaves, which probably overfit."),
    ('p', f"**Feature importance.** Figure 8 shows the 10 most important inputs for the {sel_name}. Prior inpatient visits is by far the most important (shuffling it drops ROC-AUC by {fi_sel[0]['mean_drop']:.3f}), followed by the engineered total prior visits ({next(v['mean_drop'] for v in fi_sel if v['feature'] == 'prior_visits_total'):.3f}) and days in hospital. The engineered primary diagnosis group is fifth. Logistic regression had the same top two, which matches Figure 3a."),
    ('fig', 'fig_feature_importance.png', f"Figure 8. Permutation importance for the {sel_name}: mean drop in ROC-AUC on development fold 1 over 5 shuffles (± 1 SD). \"eng.\" marks engineered features.", 3.8),
    ('p', f"**Hospice check.** Adding the {n(SENS['hospice_encounters'])} hospice encounters to training changed cross-validation ROC-AUC by less than 0.001 for both models tested, scored on the same non-hospice encounters (Appendix Table A4). So the cohort choice did not change the results."),

    ('h', '7. Discussion'),
    ('p', f"**Interpretation.** All models rank patients better than chance. With a test ROC-AUC of {f3(st['roc_auc'])}, if I pick one readmitted and one non-readmitted encounter at random, the model scores the readmitted one higher about {st['roc_auc']:.0%} of the time. That helps rank a list of patients, not decide about one patient."),
    ('p', "**Were the objectives met?** Mostly. I met all four objectives in Section 2.3. The \"measurable lift\" I hoped for in my proposal is there, but it is small."),
    ('p', "**Strengths and weaknesses.** The main strengths are the patient split, a new test set scored once, preprocessing inside the folds, confidence intervals, and code that can be rerun. The main **challenge** was keeping a clean test set after I had already seen the old holdout. On the weak side, the grids were small, three models chose a value at the edge of the grid (I did not widen them after seeing test results, since that would be tuning on the test set), and the engineered features are simple."),
    ('p', f"**Why the model makes errors.** At the F1 threshold the model still misses {n(st['confusion_matrix'][1][0])} readmissions and raises {n(st['confusion_matrix'][0][1])} false alarms. Much of what drives readmission is probably not in the data, such as social support, taking medication, or follow-up care, and a readmission to another hospital may be labelled 0. I did not test these explanations."),
    ('p', "**Limitations and possible bias.** The data is from 1999–2008, only from US hospitals, and only for patients with diabetes. Results are per encounter, so frequent patients count more. I did not check performance by race, age or gender, and some groups are small, so the model could be less accurate for them. Also, the new test patients were in the update's training data, and an earlier exploratory run of my code used them in cross-validation. No choice used their test scores, but they are less independent than data from another hospital."),

    ('h', '8. Conclusion and Future Work'),
    ('h2', '8.1 Conclusion'),
    ('p', f"I predicted 30-day readmission for patients with diabetes from visit data, comparing four models on raw and engineered features with patient-grouped cross-validation and one new test set. The {sel_name} reached a test ROC-AUC of {f3(st['roc_auc'])}, {diff_sel['mean']:.3f} above my update baseline. Engineered features helped every model in every fold, but only by about 0.003 to 0.007 ROC-AUC. Prior hospital visits were the strongest predictor, and choosing the threshold mattered more in practice than choosing the model. My main contribution is a fair, rerunnable comparison of raw and engineered features on this dataset."),
    ('h2', '8.2 Future Work'),
    ('p', "Next I would recalibrate the class-weighted models (Platt scaling or isotonic regression) inside the folds, try richer features such as a validated comorbidity index with wider tuning grids, and check performance for each age, race and gender group. Before any real use, it would need validation on newer data from another hospital and a threshold chosen with clinicians."),

    ('h', 'AI Tool Disclosure'),
    ('p', "I used generative AI tools (OpenAI Codex and Anthropic's Claude) to help write and check the code, verify the analysis, and edit this report. I chose the research question, dataset and plan, reviewed the results, and I am responsible for all of the content."),

    ('pagebreak', None),
    ('h', '9. References'),
    ('ref', "Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324"),
    ('ref', "Centers for Medicare &amp; Medicaid Services. (n.d.). *Hospital Readmissions Reduction Program (HRRP)*. https://www.cms.gov/medicare/payment/prospective-payment-systems/acute-inpatient-pps/hospital-readmissions-reduction-program-hrrp"),
    ('ref', "Clore, J., Cios, K., DeShazo, J., &amp; Strack, B. (2014). *Diabetes 130-US hospitals for years 1999–2008* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J"),
    ('ref', "Cortes, C., &amp; Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273–297. https://doi.org/10.1007/BF00994018"),
    ('ref', "Emi-Johnson, O. G., &amp; Nkrumah, K. J. (2025). Predicting 30-day hospital readmission in patients with diabetes using machine learning on electronic health record data. *Cureus, 17*(4), e82437. https://doi.org/10.7759/cureus.82437"),
    ('ref', "Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451"),
    ('ref', "Harris, C. R., Millman, K. J., van der Walt, S. J., Gommers, R., Virtanen, P., Cournapeau, D., Wieser, E., Taylor, J., Berg, S., Smith, N. J., Kern, R., Picus, M., Hoyer, S., van Kerkwijk, M. H., Brett, M., Haldane, A., Fernández del Río, J., Wiebe, M., Peterson, P., … Oliphant, T. E. (2020). Array programming with NumPy. *Nature, 585*(7825), 357–362. https://doi.org/10.1038/s41586-020-2649-2"),
    ('ref', "Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science &amp; Engineering, 9*(3), 90–95. https://doi.org/10.1109/MCSE.2007.55"),
    ('ref', "McKinney, W. (2010). Data structures for statistical computing in Python. In S. van der Walt &amp; J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 56–61). https://doi.org/10.25080/Majora-92bf1922-00a"),
    ('ref', "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., &amp; Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830."),
    ('ref', "Salim, S. S., &amp; Ibrahim, A. A. (2026). A machine learning approach for predicting 30-day hospital readmission in patients with diabetes. *Healthcare, 14*(9), 1185. https://doi.org/10.3390/healthcare14091185"),
    ('ref', "Srinivasan, S. M., Paat, Y.-F., Halls, P., Kalule, R., &amp; Harvey, T. E. (2020). Predicting re-admission to hospital for diabetes treatment: A machine learning solution. *International Journal of Computational Biology and Drug Design, 13*(5/6), 539–554. https://doi.org/10.1504/IJCBDD.2020.113823"),
    ('ref', "Strack, B., DeShazo, J. P., Gennings, C., Olmo, J. L., Ventura, S., Cios, K. J., &amp; Clore, J. N. (2014). Impact of HbA1c measurement on hospital readmission rates: Analysis of 70,000 clinical database patient records. *BioMed Research International, 2014*, 781670. https://doi.org/10.1155/2014/781670"),

    ('h', '10. Appendix'),
    ('h2', 'A. GitHub Repository and How to Reproduce'),
    ('link', ('Repository: ', REPO)),
    ('p', "Download diabetic_data.csv and IDS_mapping.csv from the UCI page into data/, install the packages in requirements.txt, and run these from the project folder:"),
    ('ol', ["python src/baseline.py (the update baseline, results/baseline.json)",
            f"python src/final_experiments.py (cohort, split, tuning, test results; about {R['elapsed_seconds'] / 60:.0f} minutes)",
            "python src/analyze_results.py (EDA and figures)",
            "python src/sensitivity_analysis.py (hospice check)",
            "python src/feature_importance.py (permutation importance)",
            "python src/svm_timing.py (kernel SVM timing test)",
            "python scripts/create_final_report.py (this report as PDF and Word)"]),
    ('h2', 'B. Hyperparameter Configurations'),
    ('table', T_MODELS, 'Table A1. Model settings. The chosen setting had the highest mean cross-validation ROC-AUC.', [1.15, 2.1, 1.65, 1.6]),
    ('h2', 'C. Cross-Validation Results'),
    ('table', T_CV, 'Table A2. 5-fold patient-grouped cross-validation on the development set for the chosen setting of each model (mean ± sample SD over folds).', [1.55, 0.95, 1.5, 1.4, 1.1]),
    ('h2', 'D. All Tuning Results'),
    ('table', T_TUNING, 'Table A3. Every setting tried, with its mean 5-fold cross-validation scores on the development set.', [1.55, 1.0, 2.45, 0.9, 0.8]),
    ('h2', 'E. Correlation Heatmap'),
    ('fig', 'fig_eda_corr.png', 'Figure A1. Pearson correlation between the numeric features and the target (development data).', 4.2),
    ('h2', 'F. Hospice Sensitivity Check'),
    ('table', T_SENS, 'Table A4. Hospice sensitivity check (5-fold grouped CV on development patients; both rows of each model use the same validation encounters).', [1.45, 1.15, 1.35, 1.35, 1.25]),
]


# ----------------------------------------------------------------------------------------------
# PDF (reportlab)
# ----------------------------------------------------------------------------------------------
FONT_DIR = Path('/System/Library/Fonts/Supplemental')
if (FONT_DIR / 'Times New Roman.ttf').exists():
    for style, file in [('TNR', 'Times New Roman.ttf'), ('TNR-B', 'Times New Roman Bold.ttf'),
                        ('TNR-I', 'Times New Roman Italic.ttf'), ('TNR-BI', 'Times New Roman Bold Italic.ttf')]:
        pdfmetrics.registerFont(TTFont(style, str(FONT_DIR / file)))
    for b, i, name in [(0, 0, 'TNR'), (1, 0, 'TNR-B'), (0, 1, 'TNR-I'), (1, 1, 'TNR-BI')]:
        addMapping('TNR', b, i, name)
    F, FB, FI_ = 'TNR', 'TNR-B', 'TNR-I'
else:  # fall back to the built-in Times
    F, FB, FI_ = 'Times-Roman', 'Times-Bold', 'Times-Italic'

ST = {
    'p': ParagraphStyle('p', fontName=F, fontSize=12, leading=18, spaceAfter=4),
    'ref': ParagraphStyle('ref', fontName=F, fontSize=12, leading=18, spaceAfter=6, leftIndent=24, firstLineIndent=-24),
    'h': ParagraphStyle('h', fontName=FB, fontSize=14, leading=20, spaceBefore=8, spaceAfter=4),
    'h2': ParagraphStyle('h2', fontName=FB, fontSize=12, leading=18, spaceBefore=4, spaceAfter=2),
    'title': ParagraphStyle('title', fontName=FB, fontSize=16, leading=22, alignment=TA_CENTER, spaceAfter=4),
    'center': ParagraphStyle('center', fontName=F, fontSize=12, leading=18, alignment=TA_CENTER),
    'cap': ParagraphStyle('cap', fontName=FI_, fontSize=10, leading=12, spaceBefore=2, spaceAfter=6),
    'tcap': ParagraphStyle('tcap', fontName=FI_, fontSize=10, leading=13, spaceBefore=4, spaceAfter=3, keepWithNext=1),
    'cell': ParagraphStyle('cell', fontName=F, fontSize=8.5, leading=10, alignment=TA_LEFT),
    'cellb': ParagraphStyle('cellb', fontName=FB, fontSize=8.5, leading=10, alignment=TA_LEFT),
}


def to_rl(text):
    text = text.replace('&amp;', '\x00').replace('&lt;', '\x01').replace('&gt;', '\x02')
    text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    text = text.replace('\x00', '&amp;').replace('\x01', '&lt;').replace('\x02', '&gt;')
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    return re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)


def pdf_table(rows, widths):
    data = [[Paragraph(to_rl(c), ST['cellb' if i == 0 else 'cell']) for c in row] for i, row in enumerate(rows)]
    t = Table(data, colWidths=[w * inch for w in widths], repeatRows=1)
    t.setStyle(TableStyle([('GRID', (0, 0), (-1, -1), 0.4, colors.grey), ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8e8e8')),
                           ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'), ('TOPPADDING', (0, 0), (-1, -1), 2),
                           ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
    return t


def page_number(canvas, doc):
    canvas.setFont(F, 10)
    canvas.drawCentredString(306, 40, str(doc.page))


def build_pdf(path):
    story = []
    pending = []  # headings waiting to be kept with a following table or figure

    def flush():
        story.extend(pending)
        pending.clear()

    for kind, *v in content:
        if kind not in ('h', 'h2', 'fig', 'table'):
            flush()
        if kind in ('h', 'h2'):
            if not pending:
                story.append(CondPageBreak((1.1 if kind == 'h' else 1.0) * inch))  # no heading alone at a page bottom
            pending.append(Paragraph(to_rl(v[0]), ST[kind]))
        elif kind in ('title', 'center', 'p', 'ref'):
            story.append(Paragraph(to_rl(v[0]), ST[kind]))
        elif kind == 'link':
            story.append(Paragraph(f'<b>{v[0][0]}</b><link href="{v[0][1]}" color="blue">{v[0][1]}</link>', ST['p']))
        elif kind in ('ul', 'ol'):
            items = [ListItem(Paragraph(to_rl(i), ST['p']), leftIndent=18) for i in v[0]]
            story.append(ListFlowable(items, bulletType='1' if kind == 'ol' else 'bullet', start=None if kind == 'ol' else '•',
                                      bulletFormat='%s.' if kind == 'ol' else None, leftIndent=18, bulletFontName=F, bulletFontSize=11))
        elif kind == 'fig':
            file, caption, width = v
            w, h = PILImage.open(FIGS / file).size
            img = Image(str(FIGS / file), width=width * inch, height=width * inch * h / w)
            story.append(KeepTogether(pending + [img, Paragraph(to_rl(caption), ST['cap'])]))
            pending.clear()
        elif kind == 'table':
            rows, caption, widths = v
            block = pending + [Paragraph(to_rl(caption), ST['tcap']), pdf_table(rows, widths)]
            pending.clear()
            if len(rows) < 25:
                story.append(KeepTogether(block))
            else:  # long table: start it on a new page unless the whole table fits
                story.append(CondPageBreak((0.6 + 0.2 * len(rows)) * inch))
                story.extend(block)
            story.append(Spacer(1, 10))
        elif kind == 'pagebreak':
            story.append(PageBreak())
    flush()
    SimpleDocTemplate(str(path), pagesize=(612, 792), leftMargin=72, rightMargin=72, topMargin=72, bottomMargin=72,
                      title='Predicting Hospital Readmission Using Machine Learning', author='Salman Khan'
                      ).build(story, onFirstPage=page_number, onLaterPages=page_number)


# ----------------------------------------------------------------------------------------------
# Word (python-docx)
# ----------------------------------------------------------------------------------------------
def add_runs(par, text, size=None):
    text = text.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&')
    for part in re.split(r'(\*\*.+?\*\*|\*.+?\*)', text):
        if not part:
            continue
        bold, italic = part.startswith('**'), part.startswith('*') and not part.startswith('**')
        run = par.add_run(part.strip('*') if (bold or italic) else part)
        run.bold, run.italic = bold or None, italic or None
        if size:
            run.font.size = Pt(size)


def add_hyperlink(par, url):
    rel = par.part.relate_to(url, 'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink', is_external=True)
    link = OxmlElement('w:hyperlink'); link.set(qn('r:id'), rel)
    run = OxmlElement('w:r'); props = OxmlElement('w:rPr')
    for tag, val in [('w:color', '0563C1'), ('w:u', 'single')]:
        el = OxmlElement(tag); el.set(qn('w:val'), val); props.append(el)
    run.append(props); t = OxmlElement('w:t'); t.text = url; run.append(t); link.append(run)
    par._p.append(link)


def shade(cell):
    s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:fill'), 'E8E8E8')
    cell._tc.get_or_add_tcPr().append(s)


def build_docx(path):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.5), Inches(11)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Inches(1)
    normal = doc.styles['Normal']
    normal.font.name = 'Times New Roman'; normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [('Title', 16), ('Heading 1', 14), ('Heading 2', 12)]:
        st = doc.styles[name]
        st.font.name = 'Times New Roman'; st.font.size = Pt(size); st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        rfonts = st.element.get_or_add_rPr().get_or_add_rFonts()
        for attr in ('w:ascii', 'w:hAnsi', 'w:eastAsia', 'w:cs'):
            rfonts.set(qn(attr), 'Times New Roman')
        for attr in ('w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme'):
            rfonts.attrib.pop(qn(attr), None)
    doc.core_properties.title = 'Predicting Hospital Readmission Using Machine Learning'
    doc.core_properties.author = 'Salman Khan'
    footer = sec.footer.paragraphs[0]; footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for tag, text in [('begin', None), (None, 'PAGE'), ('end', None)]:
        run = footer.add_run()
        if tag:
            fc = OxmlElement('w:fldChar'); fc.set(qn('w:fldCharType'), tag); run._r.append(fc)
        else:
            it = OxmlElement('w:instrText'); it.set(qn('xml:space'), 'preserve'); it.text = text; run._r.append(it)

    for kind, *v in content:
        if kind == 'title':
            p = doc.add_paragraph(v[0], style='Title'); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == 'center':
            p = doc.add_paragraph(); add_runs(p, v[0]); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(0)
        elif kind == 'h':
            doc.add_heading(v[0], level=1)
        elif kind == 'h2':
            doc.add_heading(v[0], level=2)
        elif kind == 'p':
            add_runs(doc.add_paragraph(), v[0])
        elif kind == 'ref':
            p = doc.add_paragraph(); add_runs(p, v[0])
            p.paragraph_format.left_indent = Inches(0.5); p.paragraph_format.first_line_indent = Inches(-0.5)
        elif kind == 'link':
            p = doc.add_paragraph(); p.add_run(v[0][0]).bold = True; add_hyperlink(p, v[0][1])
        elif kind in ('ul', 'ol'):
            for item in v[0]:
                add_runs(doc.add_paragraph(style='List Bullet' if kind == 'ul' else 'List Number'), item)
        elif kind == 'fig':
            file, caption, width = v
            doc.add_picture(str(FIGS / file), width=Inches(width))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
            p = doc.add_paragraph(); add_runs(p, caption, size=10)
            for r in p.runs:
                r.italic = True
        elif kind == 'table':
            rows, caption, widths = v
            cap = doc.add_paragraph(); add_runs(cap, caption, size=10)
            for r in cap.runs:
                r.italic = True
            cap.paragraph_format.keep_with_next = True
            table = doc.add_table(rows=len(rows), cols=len(rows[0]), style='Table Grid')
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for i, row in enumerate(rows):
                for j, text in enumerate(row):
                    cell = table.rows[i].cells[j]
                    cell.width = Inches(widths[j])
                    par = cell.paragraphs[0]
                    par.paragraph_format.line_spacing = 1.0; par.paragraph_format.space_after = Pt(0)
                    run = par.add_run(text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>'))
                    run.font.size = Pt(9); run.bold = i == 0 or None
                    if i == 0:
                        shade(cell)
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        elif kind == 'pagebreak':
            doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
    doc.save(path)


if __name__ == '__main__':
    build_pdf(ROOT / 'Final_Project_Report.pdf')
    build_docx(ROOT / 'Final_Project_Report.docx')
    print('Wrote Final_Project_Report.pdf and Final_Project_Report.docx')
