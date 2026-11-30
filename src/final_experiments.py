"""Final experiments: tune and compare readmission models with patient-grouped cross-validation,
then score a new test set once.

Run from the repository root: python src/final_experiments.py

Split plan (from the project update):
- The update's holdout (20% of patients, GroupShuffleSplit random_state=42) was already inspected,
  so it is NOT used as the test set. Its patients go into the development data.
- The new test set is 20% of the patients from the update's training portion. It is used only once,
  after every model choice is made.
- Hyperparameters are tuned with 5-fold GroupKFold on the development data. The decision threshold
  is chosen from the out-of-fold predictions, not from the test set.
"""
from pathlib import Path
import json
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
SEED = 42
N_BOOT = 1000
RAW_CAT = ['race', 'gender', 'age', 'admission_type_id', 'change', 'diabetesMed']
RAW_NUM = ['time_in_hospital', 'num_lab_procedures', 'num_procedures', 'num_medications',
           'number_outpatient', 'number_emergency', 'number_inpatient', 'number_diagnoses']
DRUGS = ['metformin', 'repaglinide', 'nateglinide', 'chlorpropamide', 'glimepiride',
         'acetohexamide', 'glipizide', 'glyburide', 'tolbutamide', 'pioglitazone',
         'rosiglitazone', 'acarbose', 'miglitol', 'troglitazone', 'tolazamide',
         'examide', 'citoglipton', 'insulin', 'glyburide-metformin', 'glipizide-metformin',
         'glimepiride-pioglitazone', 'metformin-rosiglitazone', 'metformin-pioglitazone']
EXPIRED = [11, 19, 20, 21]
HOSPICE = [13, 14]
EXCLUDED = sorted(EXPIRED + HOSPICE)
FLAG_SHARE = 0.20  # second operating point: flag the 20% highest-risk encounters

# Small grids, tuned on mean cross-validation ROC-AUC.
GRIDS = {
    'logistic': [{'C': c} for c in (0.01, 0.1, 1.0)],
    'linear_svm': [{'C': c} for c in (0.001, 0.01, 0.1)],
    'random_forest': [{'min_samples_leaf': leaf} for leaf in (5, 20, 50)],
    'gradient_boosting': [{'learning_rate': lr, 'max_leaf_nodes': leaves}
                          for lr in (0.05, 0.1) for leaves in (15, 31)],
}
MODELS = list(GRIDS)


def diagnosis_group(value):
    """Map an ICD-9 code to a broad group (the grouping used by Strack et al., 2014)."""
    if pd.isna(value):
        return 'missing'
    text = str(value)
    if text.startswith(('E', 'V')):
        return 'supplementary'
    try:
        code = float(text)
    except ValueError:
        return 'other'
    if 250 <= code < 251:
        return 'diabetes'
    if 390 <= code < 460 or code == 785:
        return 'circulatory'
    if 460 <= code < 520 or code == 786:
        return 'respiratory'
    if 520 <= code < 580 or code == 787:
        return 'digestive'
    if 580 <= code < 630 or code == 788:
        return 'genitourinary'
    if 140 <= code < 240:
        return 'neoplasm'
    if 710 <= code < 740:
        return 'musculoskeletal'
    if 800 <= code < 1000:
        return 'injury'
    return 'other'


def build_features(df, engineered):
    x = df[RAW_CAT + RAW_NUM].copy()
    cats, nums = RAW_CAT.copy(), RAW_NUM.copy()
    if engineered:
        for col in ['diag_1', 'diag_2', 'diag_3']:
            x[col + '_group'] = df[col].map(diagnosis_group)
            cats.append(col + '_group')
        x['prior_visits_total'] = df[['number_outpatient', 'number_emergency', 'number_inpatient']].sum(axis=1)
        x['medications_changed_count'] = df[DRUGS].isin(['Up', 'Down']).sum(axis=1)
        nums += ['prior_visits_total', 'medications_changed_count']
        for group in ['diabetes', 'circulatory', 'respiratory', 'genitourinary']:
            x['any_' + group] = x[['diag_1_group', 'diag_2_group', 'diag_3_group']].eq(group).any(axis=1).astype(int)
            nums.append('any_' + group)
    x[cats] = x[cats].astype('object').fillna('Missing').astype(str)
    return x, cats, nums


def make_model(kind, cats, nums, params=None):
    params = params or {}
    numeric = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    if kind == 'gradient_boosting':
        # Categories are passed as native categorical features, so there is no made-up order.
        categorical = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        mask = [False] * len(nums) + [True] * len(cats)
        estimator = HistGradientBoostingClassifier(max_iter=200, l2_regularization=1.0, categorical_features=mask,
                                                   random_state=SEED, **params)
    else:
        categorical = OneHotEncoder(handle_unknown='ignore')
        if kind == 'logistic':
            estimator = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=SEED, **params)
        elif kind == 'linear_svm':
            estimator = LinearSVC(class_weight='balanced', dual=False, max_iter=5000, random_state=SEED, **params)
        elif kind == 'random_forest':
            estimator = RandomForestClassifier(n_estimators=200, max_features='sqrt', class_weight='balanced_subsample',
                                               n_jobs=-1, random_state=SEED, **params)
        elif kind == 'update_baseline':
            estimator = LogisticRegression(max_iter=1000)  # exact settings from the project update
        else:
            raise ValueError(kind)
    return Pipeline([('preprocess', ColumnTransformer([('num', numeric, nums), ('cat', categorical, cats)])),
                     ('model', estimator)])


def score(model, x):
    """Probability of readmission, or the decision score for the SVM (which has no probabilities)."""
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(x)[:, 1]
    return model.decision_function(x)


def has_probability(kind):
    return kind != 'linear_svm'


def metrics(y, s, threshold, probabilistic):
    pred = (s >= threshold).astype(int)
    out = {'roc_auc': float(roc_auc_score(y, s)), 'average_precision': float(average_precision_score(y, s)),
           'accuracy': float(accuracy_score(y, pred)), 'precision': float(precision_score(y, pred, zero_division=0)),
           'recall': float(recall_score(y, pred, zero_division=0)), 'f1': float(f1_score(y, pred, zero_division=0)),
           'flagged_share': float(pred.mean()), 'confusion_matrix': confusion_matrix(y, pred).tolist()}
    out['brier'] = float(brier_score_loss(y, s)) if probabilistic else None
    return out


def f1_threshold(y, s):
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])


def run_cv(kind, x, y, groups, folds, params):
    oof = np.zeros(len(y))
    fold_scores = []
    for fold, (tr, va) in enumerate(folds, 1):
        model = make_model(kind, *x[1:], params).fit(x[0].iloc[tr], y[tr])
        s = score(model, x[0].iloc[va])
        oof[va] = s
        fold_scores.append({'fold': fold, 'roc_auc': float(roc_auc_score(y[va], s)),
                            'average_precision': float(average_precision_score(y[va], s))})
    summary = {}
    for m in ['roc_auc', 'average_precision']:
        vals = [f[m] for f in fold_scores]
        summary[m + '_mean'] = float(np.mean(vals))
        summary[m + '_std'] = float(np.std(vals, ddof=1))
    return oof, fold_scores, summary


def patient_bootstrap(y, scores, patients, n_boot=N_BOOT, seed=SEED):
    """Resample test patients (not encounters) with replacement; return ROC-AUC per resample per model."""
    rng = np.random.default_rng(seed)
    codes, inverse = np.unique(patients, return_inverse=True)
    rows_by_patient = np.split(np.argsort(inverse, kind='stable'), np.cumsum(np.bincount(inverse))[:-1])
    out = {k: [] for k in scores}
    for _ in range(n_boot):
        pick = rng.integers(0, len(codes), len(codes))
        idx = np.concatenate([rows_by_patient[p] for p in pick])
        for k, s in scores.items():
            out[k].append(roc_auc_score(y[idx], s[idx]))
    return {k: np.array(v) for k, v in out.items()}


def main():
    started = time.time()
    full = pd.read_csv(ROOT / 'data/diabetic_data.csv', na_values='?', low_memory=False)

    # 1. The update's split, recreated exactly (same rows, groups and seed as src/baseline.py).
    old_train, old_holdout = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                                  .split(full, groups=full.patient_nbr))
    old_holdout_patients = set(full.patient_nbr.iloc[old_holdout])

    # 2. Cohort: drop expired and hospice discharges.
    excluded = full.discharge_disposition_id.isin(EXCLUDED)
    positive = full.readmitted.eq('<30')
    audit = {
        'rows': len(full), 'patients': int(full.patient_nbr.nunique()), 'columns': len(full.columns),
        'positive_all': int(positive.sum()), 'positive_rate_all': float(positive.mean()),
        'target_counts_before_exclusions': full.readmitted.value_counts().to_dict(),
        'duplicate_encounter_ids': int(full.encounter_id.duplicated().sum()),
        'duplicate_full_rows': int(full.duplicated().sum()),
        'excluded_codes': EXCLUDED, 'excluded_encounters': int(excluded.sum()),
        'excluded_positive': int((excluded & positive).sum()),
        'excluded_by_code': {str(c): {'encounters': int(full.discharge_disposition_id.eq(c).sum()),
                                      'positive': int((full.discharge_disposition_id.eq(c) & positive).sum())}
                             for c in EXCLUDED},
        'missing_percent_all': full.isna().mean().mul(100).round(2).to_dict(),
    }
    df = full.loc[~excluded].reset_index(drop=True)
    y = df.readmitted.eq('<30').astype(int).to_numpy()
    patients = df.patient_nbr.to_numpy()

    # 3. New test set: 20% of the update's training patients (never scored before).
    in_old_holdout = df.patient_nbr.isin(old_holdout_patients).to_numpy()
    candidates = np.flatnonzero(~in_old_holdout)
    _, test_pos = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                       .split(candidates, groups=patients[candidates]))
    test = np.sort(candidates[test_pos])
    is_test = np.zeros(len(df), bool)
    is_test[test] = True
    dev = np.flatnonzero(~is_test)
    audit.update({
        'cohort_encounters': len(df), 'cohort_patients': int(df.patient_nbr.nunique()),
        'cohort_positive': int(y.sum()), 'cohort_positive_rate': float(y.mean()),
        'dev_encounters': len(dev), 'dev_patients': int(len(set(patients[dev]))),
        'dev_positive': int(y[dev].sum()), 'dev_positive_rate': float(y[dev].mean()),
        'dev_from_old_holdout_encounters': int(in_old_holdout.sum()),
        'test_encounters': len(test), 'test_patients': int(len(set(patients[test]))),
        'test_positive': int(y[test].sum()), 'test_positive_rate': float(y[test].mean()),
        'dev_test_patient_overlap': len(set(patients[dev]) & set(patients[test])),
        'test_old_holdout_overlap': len(set(patients[test]) & old_holdout_patients),
    })
    np.savez_compressed(RESULTS / 'split_indices.npz', dev=dev, test=test)  # row positions after exclusions

    folds = list(GroupKFold(n_splits=5).split(dev, groups=patients[dev]))
    y_dev, y_test = y[dev], y[test]
    results = {'audit': audit, 'grids': GRIDS, 'flag_share': FLAG_SHARE, 'n_bootstrap': N_BOOT,
               'environment': {'python': platform.python_version(), 'pandas': pd.__version__,
                               'scikit_learn': sklearn.__version__, 'numpy': np.__version__,
                               'platform': platform.platform(), 'cpu_count': __import__('os').cpu_count()},
               'experiments': []}
    test_scores = {}

    # 4. The update's baseline, unchanged, as the reference model.
    x, cats, nums = build_features(df, engineered=False)
    xd = (x.iloc[dev], cats, nums)
    oof, fold_scores, cv_summary = run_cv('update_baseline', xd, y_dev, patients[dev], folds, {})
    model = make_model('update_baseline', cats, nums).fit(x.iloc[dev], y_dev)
    s = score(model, x.iloc[test])
    test_scores['update_baseline'] = s
    results['baseline'] = {'model': 'update_baseline', 'feature_set': 'raw', 'folds': fold_scores, **cv_summary,
                           'threshold': 0.5, 'test': metrics(y_test, s, 0.5, True),
                           'test_at_f1_threshold': metrics(y_test, s, f1_threshold(y_dev, oof), True)}
    print('baseline done', round(cv_summary['roc_auc_mean'], 4), flush=True)

    # 5. Tune every model on both feature sets with grouped CV; keep the best setting by mean ROC-AUC.
    for engineered in [False, True]:
        fs = 'engineered' if engineered else 'raw'
        x, cats, nums = build_features(df, engineered)
        xd = (x.iloc[dev], cats, nums)
        for kind in MODELS:
            tried = []
            best = None
            for params in GRIDS[kind]:
                oof, fold_scores, cv_summary = run_cv(kind, xd, y_dev, patients[dev], folds, params)
                tried.append({'params': params, **cv_summary})
                print(kind, fs, params, round(cv_summary['roc_auc_mean'], 4), flush=True)
                if best is None or cv_summary['roc_auc_mean'] > best[2]['roc_auc_mean']:
                    best = (oof, fold_scores, cv_summary, params)
            oof, fold_scores, cv_summary, params = best
            t_f1 = f1_threshold(y_dev, oof)
            t_top = float(np.quantile(oof, 1 - FLAG_SHARE))
            model = make_model(kind, cats, nums, params).fit(x.iloc[dev], y_dev)
            s = score(model, x.iloc[test])
            key = f'{kind}_{fs}'
            test_scores[key] = s
            np.savez_compressed(RESULTS / f'predictions_{key}.npz', y_dev=y_dev, oof_score=oof,
                                y_test=y_test, test_score=s)
            prob = has_probability(kind)
            results['experiments'].append({
                'model': kind, 'feature_set': fs, 'probabilistic': prob, 'tuning': tried, 'best_params': params,
                'folds': fold_scores, **cv_summary,
                'oof': metrics(y_dev, oof, t_f1, prob),
                'threshold_f1': t_f1, 'threshold_top_share': t_top,
                'test': metrics(y_test, s, t_f1, prob), 'test_top_share': metrics(y_test, s, t_top, prob)})
            (RESULTS / 'final_experiments.json').write_text(json.dumps(results, indent=2) + '\n')

    # 6. Fold-by-fold comparison of engineered vs raw (same folds for both).
    paired = {}
    exp = {(e['model'], e['feature_set']): e for e in results['experiments']}
    for kind in MODELS:
        for m in ['roc_auc', 'average_precision']:
            diffs = [b[m] - a[m] for a, b in zip(exp[(kind, 'raw')]['folds'], exp[(kind, 'engineered')]['folds'])]
            paired[f'{kind}_{m}'] = {'differences': diffs, 'mean_difference': float(np.mean(diffs)),
                                     'folds_engineered_better': int(sum(d > 0 for d in diffs))}
    results['paired_folds'] = paired

    # 7. Patient-level bootstrap on the test set: 95% intervals for ROC-AUC and for engineered - raw.
    boot = patient_bootstrap(y_test, test_scores, patients[test])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    results['bootstrap'] = {
        'roc_auc_ci': {k: ci(v) for k, v in boot.items()},
        'engineered_minus_raw': {kind: {'mean': float(np.mean(boot[f'{kind}_engineered'] - boot[f'{kind}_raw'])),
                                        'ci': ci(boot[f'{kind}_engineered'] - boot[f'{kind}_raw']),
                                        'share_above_zero': float(np.mean(boot[f'{kind}_engineered'] > boot[f'{kind}_raw']))}
                                 for kind in MODELS}}
    best = max(results['experiments'], key=lambda e: e['roc_auc_mean'])
    results['selected_model'] = {'model': best['model'], 'feature_set': best['feature_set'],
                                 'reason': 'highest mean cross-validation ROC-AUC on the development data'}
    diff = boot[f"{best['model']}_{best['feature_set']}"] - boot['update_baseline']
    results['bootstrap']['selected_minus_baseline'] = {'mean': float(diff.mean()), 'ci': ci(diff)}
    results['elapsed_seconds'] = round(time.time() - started, 1)
    (RESULTS / 'final_experiments.json').write_text(json.dumps(results, indent=2) + '\n')
    print('done in', results['elapsed_seconds'], 's; selected', results['selected_model'])


if __name__ == '__main__':
    main()
