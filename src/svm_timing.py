"""Time a kernel (RBF) SVM on growing samples of the development data, to decide if it is practical.

Run after final_experiments.py: python src/svm_timing.py  (writes results/svm_timing.json)
"""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from final_experiments import EXCLUDED, build_features

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / 'data/diabetic_data.csv', na_values='?', low_memory=False)
df = df.loc[~df.discharge_disposition_id.isin(EXCLUDED)].reset_index(drop=True)
d = df.iloc[np.load(ROOT / 'results/split_indices.npz')['dev']]
x, cats, nums = build_features(d, True)
y = d.readmitted.eq('<30').astype(int).to_numpy()
out = {'model': 'SVC(kernel=rbf, class_weight=balanced), engineered features', 'fits': []}
for rows in (5000, 10000, 20000):
    model = make_pipeline(ColumnTransformer([('num', make_pipeline(SimpleImputer(strategy='median'), StandardScaler()), nums),
                                             ('cat', OneHotEncoder(handle_unknown='ignore'), cats)]),
                          SVC(class_weight='balanced'))
    start = time.time()
    model.fit(x.iloc[:rows], y[:rows])
    out['fits'].append({'rows': rows, 'seconds': round(time.time() - start, 1)})
    print(out['fits'][-1], flush=True)
(ROOT / 'results/svm_timing.json').write_text(json.dumps(out, indent=2) + '\n')
