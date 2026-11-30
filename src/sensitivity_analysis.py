"""Hospice sensitivity check: does adding hospice encounters to training change cross-validation results?

Run after final_experiments.py: python src/sensitivity_analysis.py
Uses development patients only (never the test set). Expired encounters stay excluded.
Both versions are scored on the same non-hospice validation encounters in the same grouped folds.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from final_experiments import EXPIRED, EXCLUDED, HOSPICE, build_features, make_model, score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
r = json.loads((RESULTS / 'final_experiments.json').read_text())
best = {(e['model'], e['feature_set']): e['best_params'] for e in r['experiments']}

full = pd.read_csv(ROOT / 'data/diabetic_data.csv', na_values='?', low_memory=False)
cohort = full.loc[~full.discharge_disposition_id.isin(EXCLUDED)].reset_index(drop=True)
test_patients = set(cohort.patient_nbr.iloc[np.load(RESULTS / 'split_indices.npz')['test']])
t = full.loc[~full.discharge_disposition_id.isin(EXPIRED) & ~full.patient_nbr.isin(test_patients)].reset_index(drop=True)
y = t.readmitted.eq('<30').to_numpy().astype(int)
hospice = t.discharge_disposition_id.isin(HOSPICE).to_numpy()
x, cats, nums = build_features(t, True)
folds = list(GroupKFold(n_splits=5).split(x, y, groups=t.patient_nbr))

out = {'description': 'Development patients only; same grouped folds; both versions scored on the same non-hospice '
                      'validation encounters. Folds differ from the main experiment because hospice rows are added.',
       'encounters_including_hospice': len(t), 'hospice_encounters': int(hospice.sum()),
       'hospice_positive': int(y[hospice].sum()), 'models': []}
for kind in ['logistic', r['selected_model']['model']]:
    if any(m['model'] == kind for m in out['models']):
        continue
    for include in [False, True]:
        fold_results = []
        for i, (tr, va) in enumerate(folds, 1):
            tr = tr if include else tr[~hospice[tr]]
            va = va[~hospice[va]]
            model = make_model(kind, cats, nums, best[(kind, 'engineered')]).fit(x.iloc[tr], y[tr])
            s = score(model, x.iloc[va])
            fold_results.append({'fold': i, 'roc_auc': float(roc_auc_score(y[va], s)),
                                 'average_precision': float(average_precision_score(y[va], s)),
                                 'train_encounters': len(tr), 'validation_encounters': len(va)})
        row = {'model': kind, 'params': best[(kind, 'engineered')], 'include_hospice_in_training': include, 'folds': fold_results}
        for m in ['roc_auc', 'average_precision']:
            row[m + '_mean'] = float(np.mean([f[m] for f in fold_results]))
            row[m + '_std'] = float(np.std([f[m] for f in fold_results], ddof=1))
        out['models'].append(row)
        print(kind, 'include_hospice =', include, 'ROC-AUC', round(row['roc_auc_mean'], 4), flush=True)
(RESULTS / 'sensitivity_analysis.json').write_text(json.dumps(out, indent=2) + '\n')
