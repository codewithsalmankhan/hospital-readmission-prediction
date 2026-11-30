"""Which inputs matter most? Permutation importance on one development fold (never the test set).

Run after final_experiments.py: python src/feature_importance.py
For the selected model and logistic regression (engineered features, tuned settings), fit on folds 2-5
of the development data and measure the drop in ROC-AUC on fold 1 when each input column is shuffled.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GroupKFold

from final_experiments import EXCLUDED, SEED, build_features, make_model

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
r = json.loads((RESULTS / 'final_experiments.json').read_text())
best = {(e['model'], e['feature_set']): e['best_params'] for e in r['experiments']}
full = pd.read_csv(ROOT / 'data/diabetic_data.csv', na_values='?', low_memory=False)
df = full.loc[~full.discharge_disposition_id.isin(EXCLUDED)].reset_index(drop=True)
dev = np.load(RESULTS / 'split_indices.npz')['dev']
d = df.iloc[dev].reset_index(drop=True)
y = d.readmitted.eq('<30').astype(int).to_numpy()
x, cats, nums = build_features(d, True)
tr, va = next(iter(GroupKFold(n_splits=5).split(x, y, groups=d.patient_nbr)))

out = {'description': 'Mean drop in validation ROC-AUC over 5 shuffles; fit on development folds 2-5, scored on fold 1.',
       'models': {}}
models = [r['selected_model']['model']] + (['logistic'] if r['selected_model']['model'] != 'logistic' else [])
for kind in models:
    model = make_model(kind, cats, nums, best[(kind, 'engineered')]).fit(x.iloc[tr], y[tr])
    imp = permutation_importance(model, x.iloc[va], y[va], scoring='roc_auc', n_repeats=5, random_state=SEED, n_jobs=1)
    order = np.argsort(-imp.importances_mean)
    out['models'][kind] = [{'feature': x.columns[i], 'mean_drop': float(imp.importances_mean[i]),
                            'std': float(imp.importances_std[i])} for i in order]
    print(kind, [(x.columns[i], round(imp.importances_mean[i], 4)) for i in order[:6]], flush=True)
(RESULTS / 'feature_importance.json').write_text(json.dumps(out, indent=2) + '\n')

# Figure: top 10 inputs for the selected model.
NAMES = {'number_inpatient': 'Prior inpatient visits', 'prior_visits_total': 'Total prior visits (engineered)',
         'number_emergency': 'Prior emergency visits', 'number_outpatient': 'Prior outpatient visits',
         'number_diagnoses': 'Number of diagnoses', 'time_in_hospital': 'Days in hospital',
         'num_medications': 'Number of medications', 'num_lab_procedures': 'Lab procedures',
         'num_procedures': 'Procedures', 'age': 'Age group', 'admission_type_id': 'Admission type',
         'diag_1_group': 'Primary diagnosis group (eng.)', 'diag_2_group': 'Diagnosis 2 group (eng.)',
         'diag_3_group': 'Diagnosis 3 group (eng.)', 'medications_changed_count': 'Medications changed (eng.)',
         'any_diabetes': 'Any diabetes diagnosis (eng.)', 'any_circulatory': 'Any circulatory diagnosis (eng.)',
         'any_respiratory': 'Any respiratory diagnosis (eng.)', 'any_genitourinary': 'Any genitourinary diagnosis (eng.)',
         'race': 'Race', 'gender': 'Gender', 'change': 'Medication change', 'diabetesMed': 'Diabetes medication'}
rows = out['models'][models[0]][:10][::-1]
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 11,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 200, 'savefig.bbox': 'tight'})
fig, ax = plt.subplots(figsize=(6.2, 3.3))
ax.barh([NAMES.get(v['feature'], v['feature']) for v in rows], [v['mean_drop'] for v in rows],
        xerr=[v['std'] for v in rows], color='#2a78d6', height=0.6, error_kw={'elinewidth': 1, 'capsize': 2, 'ecolor': '#52514e'})
ax.set_xlabel('Drop in validation ROC-AUC when the input is shuffled')
ax.grid(axis='x', color='#e4e3df', linewidth=0.6); ax.set_axisbelow(True)
fig.savefig(RESULTS / 'figures' / 'fig_feature_importance.png')
plt.close(fig)
