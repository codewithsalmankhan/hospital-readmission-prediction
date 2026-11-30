"""EDA on the development data, plus the figures for the final report.

Run after final_experiments.py: python src/analyze_results.py
EDA uses only the development encounters, so nothing about the test set shaped any choice.
Writes results/eda_audit.json, results/calibration_summary.json and PNG figures in results/figures/.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from final_experiments import EXCLUDED, RAW_NUM, MODELS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIG = RESULTS / 'figures'
FIG.mkdir(exist_ok=True)

# Validated categorical palette (slots 1-4) plus neutral ink and a gray reference.
BLUE, ORANGE, AQUA, YELLOW = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
INK, INK2, GRID, GRAY = '#0b0b0b', '#52514e', '#e4e3df', '#8a8984'
MODEL_COLOR = {'logistic': BLUE, 'linear_svm': ORANGE, 'random_forest': AQUA, 'gradient_boosting': YELLOW}
LABEL = {'logistic': 'Logistic regression', 'linear_svm': 'Linear SVM', 'random_forest': 'Random forest',
         'gradient_boosting': 'Gradient boosting', 'update_baseline': 'Update baseline'}
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                     'font.size': 11, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'figure.dpi': 200, 'savefig.bbox': 'tight'})


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


def workflow_figure():
    steps = ['UCI data\n101,766\nencounters', 'Cohort:\ndrop expired\n/ hospice', 'Patient split:\ndevelopment\n/ new test', 'EDA and\nfeatures\n(dev. only)',
             '5-fold\ngrouped CV:\ntune 4 models\nx 2 feature sets', 'Pick model\nand threshold\n(out-of-fold)', 'Score new\ntest set once\n+ bootstrap']
    fig, ax = plt.subplots(figsize=(8, 1.9))
    ax.set_axis_off(); ax.set_xlim(0, len(steps)); ax.set_ylim(0, 1)
    for i, text in enumerate(steps):
        face = '#eaf2fb' if i < 4 else '#fdeee6'
        ax.add_patch(FancyBboxPatch((i + 0.06, 0.12), 0.84, 0.76, boxstyle='round,pad=0.02,rounding_size=0.06',
                                    facecolor=face, edgecolor=INK2, linewidth=0.8))
        ax.text(i + 0.48, 0.5, text, ha='center', va='center', fontsize=8.2, color=INK, linespacing=1.15)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((i + 0.9, 0.5), (i + 1.06, 0.5), arrowstyle='-|>', mutation_scale=9,
                                         color=INK2, linewidth=0.9))
    save(fig, 'fig_workflow.png')


def eda(df):
    pos = df.readmitted.eq('<30')
    out = {'encounters': len(df), 'positive': int(pos.sum()), 'positive_rate': float(pos.mean()),
           'repeat_encounters': int(df.patient_nbr.duplicated().sum()),
           'patients_with_repeat_visits': int((df.patient_nbr.value_counts() > 1).sum()),
           'missing_percent': df.isna().mean().mul(100).round(2).sort_values(ascending=False).head(8).to_dict()}
    # Outliers by the 1.5 x IQR rule (counted, not removed).
    out['iqr_outliers'] = {}
    for c in RAW_NUM:
        q1, q3 = df[c].quantile([.25, .75])
        hi = q3 + 1.5 * (q3 - q1)
        out['iqr_outliers'][c] = {'q1': float(q1), 'median': float(df[c].median()), 'q3': float(q3),
                                  'upper_fence': float(hi), 'max': float(df[c].max()),
                                  'count_above': int((df[c] > hi).sum()), 'percent_above': float((df[c] > hi).mean() * 100)}
    medians = df.groupby(pos)[['time_in_hospital', 'num_medications', 'num_lab_procedures', 'number_inpatient']].mean()
    out['mean_by_class'] = {c: {'not_readmitted_30': float(medians.loc[False, c]), 'readmitted_30': float(medians.loc[True, c])}
                            for c in medians}
    inpatient_bin = df.number_inpatient.clip(upper=5)
    out['rate_by_prior_inpatient'] = {('5+' if k == 5 else str(int(k))): {'encounters': int(n), 'rate': float(r)}
                                      for k, (r, n) in pos.groupby(inpatient_bin).agg(['mean', 'size']).iterrows()}
    out['rate_by_age'] = {k: {'encounters': int(n), 'rate': float(r)} for k, (r, n) in pos.groupby(df.age).agg(['mean', 'size']).iterrows()}
    out['rate_by_gender'] = {k: {'encounters': int(n), 'rate': float(r)} for k, (r, n) in pos.groupby(df.gender).agg(['mean', 'size']).iterrows()}
    out['rate_by_race'] = {k: {'encounters': int(n), 'rate': float(r)}
                           for k, (r, n) in pos.groupby(df.race.fillna('Missing')).agg(['mean', 'size']).iterrows()}
    cols = RAW_NUM + ['readmitted_30']
    corr = df.assign(readmitted_30=pos.astype(int))[cols].corr()
    out['correlation_with_target'] = corr['readmitted_30'].drop('readmitted_30').round(3).to_dict()
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(RAW_NUM) for b in RAW_NUM[i + 1:]]
    a, b, v = max(pairs, key=lambda t: abs(t[2]))
    out['strongest_feature_pair'] = {'a': a, 'b': b, 'r': float(v)}

    # Figure: target distribution and missing values.
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1, 1.3]})
    counts = [int((~pos).sum()), int(pos.sum())]
    axes[0].bar(['Not readmitted\nwithin 30 days', 'Readmitted\nwithin 30 days'], counts, color=[BLUE, ORANGE], width=0.6)
    axes[0].set_ylim(0, max(counts) * 1.2)
    for i, v in enumerate(counts):
        axes[0].text(i, v + max(counts) * 0.02, f'{v:,}\n({v / len(df):.2%})', ha='center', va='bottom', fontsize=9, color=INK)
    axes[0].set_ylabel('Encounters'); axes[0].set_title('(a) Target classes', fontsize=10, loc='left')
    axes[0].grid(axis='x', visible=False)
    miss = df.isna().mean().mul(100).sort_values(ascending=False).head(6).sort_values()
    axes[1].barh(miss.index, miss.values, color=BLUE, height=0.6)
    for i, v in enumerate(miss.values):
        axes[1].text(v + 1, i, f'{v:.2f}%', va='center', fontsize=9, color=INK)
    axes[1].set_xlim(0, 115); axes[1].set_xlabel('Missing (%)'); axes[1].grid(axis='y', visible=False)
    axes[1].set_title('(b) Fields with the most missing values', fontsize=10, loc='left')
    fig.tight_layout(); save(fig, 'fig_eda_target_missing.png')

    # Figure: histograms and box plots by class.
    cols3 = [('time_in_hospital', 'Days in hospital'), ('num_medications', 'Number of medications'),
             ('num_lab_procedures', 'Number of lab procedures')]
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.6))
    for j, (c, name) in enumerate(cols3):
        bins = np.arange(0.5, df[c].max() + 1.5, 1) if c == 'time_in_hospital' else 30
        for flag, color, lab in [(False, BLUE, 'Not readmitted <30'), (True, ORANGE, 'Readmitted <30')]:
            axes[0, j].hist(df.loc[pos.eq(flag), c], bins=bins, density=True, histtype='step', linewidth=1.5, color=color, label=lab)
        axes[0, j].set_xlabel(name); axes[0, j].set_ylabel('Share of encounters' if j == 0 else '')
        bp = axes[1, j].boxplot([df.loc[~pos, c], df.loc[pos, c]], vert=False, widths=0.5, patch_artist=True,
                                flierprops={'marker': 'o', 'markersize': 2, 'alpha': 0.3, 'markeredgecolor': GRAY})
        for patch, color in zip(bp['boxes'], [BLUE, ORANGE]):
            patch.set_facecolor(color); patch.set_alpha(0.35); patch.set_edgecolor(color)
        for med in bp['medians']:
            med.set_color(INK)
        axes[1, j].set_yticks([1, 2], ['Not\nreadmitted', 'Readmitted'] if j == 0 else ['', ''])
        axes[1, j].set_xlabel(name)
    axes[0, 0].legend(fontsize=9)
    axes[0, 0].set_title('(a) Histograms by class', fontsize=10, loc='left')
    axes[1, 0].set_title('(b) Box plots by class (dots are 1.5 x IQR outliers)', fontsize=10, loc='left')
    fig.tight_layout(); save(fig, 'fig_eda_hist_box.png')

    # Figure: readmission rate by prior inpatient visits and by age.
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.8), gridspec_kw={'width_ratios': [1, 1.6]})
    for ax, table, title, xlabel in [(axes[0], out['rate_by_prior_inpatient'], '(a) By inpatient visits in the year before', 'Prior inpatient visits'),
                                     (axes[1], out['rate_by_age'], '(b) By age group', 'Age group')]:
        keys = list(table)
        ax.bar(range(len(keys)), [table[k]['rate'] * 100 for k in keys], color=BLUE, width=0.6)
        ax.axhline(out['positive_rate'] * 100, color=INK2, linestyle='--', linewidth=1,
                   label=f"Overall rate ({out['positive_rate']:.2%})")
        ax.set_xticks(range(len(keys)), [k.strip('[)').replace('-', '–') for k in keys], fontsize=9)
        ax.set_xlabel(xlabel); ax.set_title(title, fontsize=10, loc='left'); ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Readmitted within 30 days (%)')
    axes[0].legend(fontsize=9, loc='upper left')
    fig.tight_layout(); save(fig, 'fig_eda_rates.png')

    # Figure: correlation heatmap (diverging, neutral midpoint).
    cmap = LinearSegmentedColormap.from_list('div', [BLUE, '#f0efec', ORANGE])
    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
    short = {'time_in_hospital': 'days in hospital', 'num_lab_procedures': 'lab procedures', 'num_procedures': 'procedures',
             'num_medications': 'medications', 'number_outpatient': 'outpatient visits', 'number_emergency': 'emergency visits',
             'number_inpatient': 'inpatient visits', 'number_diagnoses': 'diagnoses', 'readmitted_30': 'READMITTED <30'}
    names = [short[c] for c in cols]
    ax.set_xticks(range(len(cols)), names, rotation=45, ha='right', fontsize=9); ax.set_yticks(range(len(cols)), names, fontsize=9)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f'{corr.values[i, j]:.2f}', ha='center', va='center', fontsize=7, color=INK)
    fig.colorbar(im, ax=ax, fraction=0.04, label='Pearson correlation')
    save(fig, 'fig_eda_corr.png')
    return out


def result_figures(r):
    exp = {(e['model'], e['feature_set']): e for e in r['experiments']}
    base = r['baseline']

    # CV comparison: raw vs engineered, mean +/- SD across folds.
    fig, ax = plt.subplots(figsize=(7, 3.0))
    xs = np.arange(len(MODELS))
    for k, (fs, color) in enumerate([('raw', BLUE), ('engineered', ORANGE)]):
        means = [exp[(m, fs)]['roc_auc_mean'] for m in MODELS]
        sds = [exp[(m, fs)]['roc_auc_std'] for m in MODELS]
        ax.bar(xs + (k - 0.5) * 0.36, means, 0.34, yerr=sds, color=color, label=f'{fs.capitalize()} features',
               error_kw={'elinewidth': 1, 'capsize': 3, 'ecolor': INK2})
        for x0, m in zip(xs + (k - 0.5) * 0.36, means):
            ax.text(x0, m + 0.009, f'{m:.3f}', ha='center', fontsize=9, color=INK)
    ax.axhline(base['roc_auc_mean'], color=GRAY, linestyle='--', linewidth=1.2, label='Update baseline')
    ax.set_ylim(0.6, 0.665); ax.set_xticks(xs, [LABEL[m] for m in MODELS]); ax.set_ylabel('Mean CV ROC-AUC')
    ax.grid(axis='x', visible=False); ax.legend(fontsize=9, ncol=3, loc='upper left')
    save(fig, 'fig_cv_compare.png')

    # ROC and precision-recall curves on the test set (engineered models + baseline).
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3))
    for m in MODELS:
        p = np.load(RESULTS / f'predictions_{m}_engineered.npz')
        fpr, tpr, _ = roc_curve(p['y_test'], p['test_score'])
        pr, rc, _ = precision_recall_curve(p['y_test'], p['test_score'])
        t = exp[(m, 'engineered')]['test']
        axes[0].plot(fpr, tpr, color=MODEL_COLOR[m], linewidth=1.5, label=f"{LABEL[m]} ({t['roc_auc']:.3f})")
        axes[1].plot(rc, pr, color=MODEL_COLOR[m], linewidth=1.5, label=f"{LABEL[m]} ({t['average_precision']:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle='--', color=GRAY, linewidth=1, label='Chance (0.500)')
    axes[1].axhline(r['audit']['test_positive_rate'], linestyle='--', color=GRAY, linewidth=1,
                    label=f"Positive rate ({r['audit']['test_positive_rate']:.3f})")
    axes[0].set(xlabel='False positive rate', ylabel='True positive rate (recall)', xlim=(0, 1), ylim=(0, 1))
    axes[1].set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 0.6))
    axes[0].set_title('(a) ROC curves, legend shows ROC-AUC', fontsize=10, loc='left')
    axes[1].set_title('(b) Precision-recall, legend shows AP', fontsize=10, loc='left')
    axes[0].legend(fontsize=8.5, loc='lower right'); axes[1].legend(fontsize=8.5, loc='upper right')
    fig.tight_layout(); save(fig, 'fig_test_roc_pr.png')

    # Calibration: out-of-fold (development) and test, for the probability models.
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))
    cal = {}
    for m in ['logistic', 'random_forest', 'gradient_boosting']:
        p = np.load(RESULTS / f'predictions_{m}_engineered.npz')
        cal[m] = {}
        for ax, (y, s, split) in zip(axes, [(p['y_dev'], p['oof_score'], 'out_of_fold'), (p['y_test'], p['test_score'], 'test')]):
            frac, mean = calibration_curve(y, s, n_bins=10, strategy='quantile')
            ax.plot(mean, frac, marker='o', markersize=4, linewidth=1.5, color=MODEL_COLOR[m], label=LABEL[m])
            cal[m][split] = {'mean_predicted': float(s.mean()), 'observed_rate': float(y.mean()),
                             'brier': float(np.mean((s - y) ** 2)), 'bin_mean_predicted': mean.tolist(), 'bin_observed': frac.tolist()}
    for ax, title in zip(axes, ['(a) Out-of-fold, development data', '(b) New test set']):
        ax.plot([0, 1], [0, 1], linestyle='--', color=GRAY, linewidth=1, label='Perfect calibration')
        ax.set(xlabel='Mean predicted probability (decile bins)', ylabel='Observed readmission rate', xlim=(0, 0.8), ylim=(0, 0.8))
        ax.set_title(title, fontsize=10, loc='left'); ax.legend(fontsize=8.5, loc='upper left')
    fig.tight_layout(); save(fig, 'fig_calibration.png')
    (RESULTS / 'calibration_summary.json').write_text(json.dumps(cal, indent=2) + '\n')


def main():
    r = json.loads((RESULTS / 'final_experiments.json').read_text())
    full = pd.read_csv(ROOT / 'data/diabetic_data.csv', na_values='?', low_memory=False)
    df = full.loc[~full.discharge_disposition_id.isin(EXCLUDED)].reset_index(drop=True)
    dev = np.load(RESULTS / 'split_indices.npz')['dev']
    workflow_figure()
    summary = eda(df.iloc[dev])
    (RESULTS / 'eda_audit.json').write_text(json.dumps(summary, indent=2) + '\n')
    result_figures(r)
    print('wrote eda_audit.json, calibration_summary.json and figures')


if __name__ == '__main__':
    main()
