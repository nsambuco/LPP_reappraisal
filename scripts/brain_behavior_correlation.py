#!/usr/bin/env python3
"""
Figure: brain_behavior_scatter.png
Description: Brain-behavior dissociation scatterplots (LPP vs. behavioral
             regulation success) with per-contrast correlations and BF01.
Required packages: numpy, pandas, scipy, pingouin, matplotlib

Outputs:
  results/brain_behavior_correlation_stats.txt   — Full statistical report
  results/brain_behavior_correlation_table.csv   — Correlation table
  results/brain_behavior_difference_scores.csv   — Subject-level data
  figures/brain_behavior_scatter.png              — Main figure (300 dpi)
"""

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import pingouin as pg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os, warnings
warnings.filterwarnings('ignore')

# ============================================================
# PATHS (relative to this script)
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data', 'demo')
RESULTS_DIR = os.path.join(SCRIPT_DIR, '..', 'results')
FIGURES_DIR = os.path.join(SCRIPT_DIR, '..', 'figures')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ============================================================
# LOAD DATA
# ============================================================
print("Loading data...")
# LPP data: one row per subject × valence × instruction
lpp = pd.read_csv(os.path.join(DATA_DIR, 'demo_pooled_lpp_data.csv'))
print(f"  LPP: {lpp.shape[0]} rows, {lpp['SubjectID'].nunique()} subjects")

# Behavioral ratings: trial-level
ratings_raw = pd.read_csv(os.path.join(DATA_DIR, 'demo_pooled_ratings_107.csv'))
print(f"  Ratings: {ratings_raw.shape[0]} trials, {ratings_raw['SubjectID'].nunique()} subjects")

# ============================================================
# STEP 1: Compute subject-level means for ratings
# ============================================================
print("\nStep 1: Computing subject-level means...")
ratings_subj = (ratings_raw
    .groupby(['SubjectID', 'Valence', 'Instruction'])['Rating']
    .mean()
    .reset_index())
print(f"  Ratings aggregated: {len(ratings_subj)} rows")

# Merge on SubjectID — keep only subjects with both LPP and ratings
common_subs = set(lpp['SubjectID'].unique()) & set(ratings_subj['SubjectID'].unique())
print(f"  Common subjects: {len(common_subs)}")

lpp_m = lpp[lpp['SubjectID'].isin(common_subs)].copy()
rat_m = ratings_subj[ratings_subj['SubjectID'].isin(common_subs)].copy()

# Get cohort mapping from LPP (Discovery/Replication)
cohort_map = lpp_m[['SubjectID', 'Cohort']].drop_duplicates().set_index('SubjectID')['Cohort']

N = len(common_subs)
print(f"  Analysis sample: N = {N}")

# ============================================================
# STEP 2: Compute individual difference scores
# ============================================================
print("\nStep 2: Computing difference scores...")

def compute_diff_scores(df, val_col, score_col, valences):
    """Compute difference scores for given valences."""
    rows = []
    for sid in sorted(df['SubjectID'].unique()):
        sdata = df[df['SubjectID'] == sid]
        for val in valences:
            vdata = sdata[sdata[val_col] == val]
            vals = {}
            for instr in ['Enhance', 'View', 'Suppress']:
                row = vdata[vdata['Instruction'] == instr]
                if len(row) == 1:
                    vals[instr] = row[score_col].values[0]
                elif len(row) == 0:
                    vals[instr] = np.nan
                else:
                    vals[instr] = row[score_col].values[0]

            enhance = vals.get('Enhance', np.nan) - vals.get('View', np.nan)
            suppress = vals.get('View', np.nan) - vals.get('Suppress', np.nan)
            rng = vals.get('Enhance', np.nan) - vals.get('Suppress', np.nan)
            rows.append({
                'SubjectID': sid,
                'valence': val,
                f'{score_col}_enhance': enhance,
                f'{score_col}_suppress': suppress,
                f'{score_col}_range': rng,
            })
    return pd.DataFrame(rows)

# Behavioral difference scores per valence
beh_diffs = compute_diff_scores(rat_m, 'Valence', 'Rating', ['Pleasant', 'Unpleasant'])
beh_diffs.columns = ['SubjectID', 'valence', 'beh_enhance', 'beh_suppress', 'beh_range']

# LPP difference scores per valence
lpp_diffs = compute_diff_scores(lpp_m, 'Valence', 'LPP', ['Pleasant', 'Unpleasant'])
lpp_diffs.columns = ['SubjectID', 'valence', 'lpp_enhance', 'lpp_suppress', 'lpp_range']

# Merge behavioral and LPP
diffs = pd.merge(beh_diffs, lpp_diffs, on=['SubjectID', 'valence'])

# Compute pooled scores: average Pleasant and Unpleasant per instruction, then difference
print("  Computing pooled scores...")
pooled_rows = []
for sid in sorted(common_subs):
    # Behavioral: average across Pleasant + Unpleasant for each instruction
    srat = rat_m[rat_m['SubjectID'] == sid]
    srat_emo = srat[srat['Valence'].isin(['Pleasant', 'Unpleasant'])]
    beh_instr = srat_emo.groupby('Instruction')['Rating'].mean()

    # LPP: average across Pleasant + Unpleasant for each instruction
    slpp = lpp_m[lpp_m['SubjectID'] == sid]
    slpp_emo = slpp[slpp['Valence'].isin(['Pleasant', 'Unpleasant'])]
    lpp_instr = slpp_emo.groupby('Instruction')['LPP'].mean()

    if all(i in beh_instr.index for i in ['Enhance', 'View', 'Suppress']) and \
       all(i in lpp_instr.index for i in ['Enhance', 'View', 'Suppress']):
        pooled_rows.append({
            'SubjectID': sid,
            'valence': 'Pooled',
            'beh_enhance': beh_instr['Enhance'] - beh_instr['View'],
            'beh_suppress': beh_instr['View'] - beh_instr['Suppress'],
            'beh_range': beh_instr['Enhance'] - beh_instr['Suppress'],
            'lpp_enhance': lpp_instr['Enhance'] - lpp_instr['View'],
            'lpp_suppress': lpp_instr['View'] - lpp_instr['Suppress'],
            'lpp_range': lpp_instr['Enhance'] - lpp_instr['Suppress'],
        })

pooled_df = pd.DataFrame(pooled_rows)
all_diffs = pd.concat([diffs, pooled_df], ignore_index=True)

# Add cohort info
all_diffs['Cohort'] = all_diffs['SubjectID'].map(cohort_map)

print(f"  Total difference score rows: {len(all_diffs)}")
print(f"  Pooled: {len(pooled_df)}, Pleasant: {len(diffs[diffs['valence']=='Pleasant'])}, "
      f"Unpleasant: {len(diffs[diffs['valence']=='Unpleasant'])}")

# ============================================================
# STEP 3: Correlations
# ============================================================
print("\nStep 3: Computing correlations...")

def pearson_with_bf(x, y, n, kappa=0.707):
    """Compute Pearson r, CI, p, and JZS BF01."""
    # Drop NaN pairs
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    n = len(x)

    r, p = sp_stats.pearsonr(x, y)

    # Fisher z CI
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    ci_lo = np.tanh(z - 1.96 * se)
    ci_hi = np.tanh(z + 1.96 * se)

    # BF01 using pingouin
    bf10 = pg.bayesfactor_pearson(r, n, alternative='two-sided', kappa=kappa)
    bf01 = 1.0 / bf10

    return r, ci_lo, ci_hi, p, bf01, n

# Define the 9 correlation pairs
corr_pairs = [
    # (contrast, valence, beh_col, lpp_col)
    ('Range',    'Pooled',      'beh_range',    'lpp_range'),
    ('Suppress', 'Pooled',      'beh_suppress', 'lpp_suppress'),
    ('Enhance',  'Pooled',      'beh_enhance',  'lpp_enhance'),
    ('Range',    'Pleasant',    'beh_range',    'lpp_range'),
    ('Suppress', 'Pleasant',    'beh_suppress', 'lpp_suppress'),
    ('Enhance',  'Pleasant',    'beh_enhance',  'lpp_enhance'),
    ('Range',    'Unpleasant',  'beh_range',    'lpp_range'),
    ('Suppress', 'Unpleasant',  'beh_suppress', 'lpp_suppress'),
    ('Enhance',  'Unpleasant',  'beh_enhance',  'lpp_enhance'),
]

corr_results = []
for contrast, valence, beh_col, lpp_col in corr_pairs:
    subset = all_diffs[all_diffs['valence'] == valence].dropna(subset=[beh_col, lpp_col])
    x = subset[beh_col].values
    y = subset[lpp_col].values
    r, ci_lo, ci_hi, p, bf01, n = pearson_with_bf(x, y, len(x))

    # Interpretation
    if bf01 > 10:
        interp = "Strong evidence for H0"
    elif bf01 >= 3:
        interp = "Moderate evidence for H0"
    elif bf01 >= 1:
        interp = "Anecdotal evidence for H0"
    else:
        interp = "Evidence for H1"

    corr_results.append({
        'Contrast': contrast,
        'Valence': valence,
        'r': r,
        'CI_lo': ci_lo,
        'CI_hi': ci_hi,
        'p': p,
        'BF01': bf01,
        'n': n,
        'Interpretation': interp,
    })
    print(f"  {contrast:>8s} ({valence:>11s}): r = {r:+.3f}, p = {p:.4f}, BF01 = {bf01:.2f} [{interp}]")

corr_df = pd.DataFrame(corr_results)

# ============================================================
# STEP 4: Stats output
# ============================================================
print("\nStep 4: Writing stats output...")

# Save difference scores
diff_out = all_diffs[['SubjectID', 'Cohort', 'valence',
                       'beh_enhance', 'beh_suppress', 'beh_range',
                       'lpp_enhance', 'lpp_suppress', 'lpp_range']].copy()
diff_out.to_csv(os.path.join(RESULTS_DIR, 'brain_behavior_difference_scores.csv'), index=False)
print(f"  Saved difference scores: {len(diff_out)} rows")

# Save correlation table
corr_table = corr_df[['Contrast', 'Valence', 'r', 'CI_lo', 'CI_hi', 'p', 'BF01', 'Interpretation']].copy()
corr_table.to_csv(os.path.join(RESULTS_DIR, 'brain_behavior_correlation_table.csv'), index=False)

# Stats text report
report_lines = []
report_lines.append("=" * 70)
report_lines.append("BRAIN-BEHAVIOR DISSOCIATION: CORRELATION ANALYSIS")
report_lines.append(f"N = {N} participants")
report_lines.append("=" * 70)
report_lines.append("")

# Descriptive statistics
report_lines.append("1. DESCRIPTIVE STATISTICS FOR DIFFERENCE SCORES")
report_lines.append("-" * 70)
for val in ['Pooled', 'Pleasant', 'Unpleasant']:
    subset = all_diffs[all_diffs['valence'] == val]
    n_val = len(subset.dropna(subset=['beh_range']))
    report_lines.append(f"\n  {val} (n = {n_val}):")
    for col, label in [('beh_enhance', 'Δ Rating (Enh−View)'),
                        ('beh_suppress', 'Δ Rating (View−Sup)'),
                        ('beh_range', 'Δ Rating (Enh−Sup)'),
                        ('lpp_enhance', 'Δ LPP (Enh−View)'),
                        ('lpp_suppress', 'Δ LPP (View−Sup)'),
                        ('lpp_range', 'Δ LPP (Enh−Sup)')]:
        vals = subset[col].dropna()
        report_lines.append(f"    {label:30s}: M = {vals.mean():+.3f}, SD = {vals.std():.3f}, "
                          f"range = [{vals.min():.3f}, {vals.max():.3f}]")

report_lines.append("")
report_lines.append("=" * 70)
report_lines.append("2. CORRELATION TABLE: Behavioral vs Neural Difference Scores")
report_lines.append("-" * 70)
report_lines.append(f"  {'Contrast':>10s}  {'Valence':>11s}  {'r':>7s}  {'95% CI':>16s}  "
                    f"{'p':>8s}  {'BF01':>8s}  Interpretation")
report_lines.append("  " + "-" * 85)
for _, row in corr_df.iterrows():
    ci_str = f"[{row['CI_lo']:+.3f}, {row['CI_hi']:+.3f}]"
    bf_note = ""
    if row['BF01'] >= 3:
        bf_note = " *"
    report_lines.append(f"  {row['Contrast']:>10s}  {row['Valence']:>11s}  {row['r']:+.3f}  "
                        f"{ci_str:>16s}  {row['p']:8.4f}  {row['BF01']:8.2f}  {row['Interpretation']}{bf_note}")

report_lines.append("")
report_lines.append("  * BF01 >= 3: at least moderate evidence for the null hypothesis")

report_lines.append("")
report_lines.append("=" * 70)
report_lines.append("3. NARRATIVE SUMMARY")
report_lines.append("-" * 70)

# Count how many show moderate+ evidence for null
n_moderate = sum(1 for _, r in corr_df.iterrows() if r['BF01'] >= 3)
n_strong = sum(1 for _, r in corr_df.iterrows() if r['BF01'] >= 10)
n_sig = sum(1 for _, r in corr_df.iterrows() if r['p'] < 0.05)
any_h1 = sum(1 for _, r in corr_df.iterrows() if r['BF01'] < 1)

pooled_range = corr_df[(corr_df['Contrast'] == 'Range') & (corr_df['Valence'] == 'Pooled')].iloc[0]

report_lines.append("")
report_lines.append(f"  We computed Pearson correlations between behavioral regulation success")
report_lines.append(f"  (subjective rating change) and neural regulation (LPP modulation) for")
report_lines.append(f"  {N} participants. Nine correlations were examined: enhance, suppress,")
report_lines.append(f"  and full regulation range, each for pooled (Pleasant + Unpleasant),")
report_lines.append(f"  Pleasant-only, and Unpleasant-only conditions.")
report_lines.append(f"")
report_lines.append(f"  The primary correlation — pooled regulation range (behavioral) vs")
report_lines.append(f"  pooled regulation range (LPP) — was r = {pooled_range['r']:+.3f}, ")
report_lines.append(f"  p = {pooled_range['p']:.4f}, BF01 = {pooled_range['BF01']:.2f}.")
report_lines.append(f"")
if n_sig == 0:
    report_lines.append(f"  None of the 9 correlations reached statistical significance (all p > .05).")
else:
    report_lines.append(f"  {n_sig} of 9 correlations reached statistical significance (p < .05).")
report_lines.append(f"  {n_moderate} of 9 showed at least moderate Bayesian evidence for the null")
report_lines.append(f"  (BF01 >= 3), and {n_strong} showed strong evidence (BF01 >= 10).")
if any_h1 > 0:
    report_lines.append(f"  {any_h1} correlation(s) showed evidence favoring H1 (BF01 < 1).")
report_lines.append(f"")
report_lines.append(f"  These results support a dissociation between behavioral regulation")
report_lines.append(f"  success and LPP modulation at the individual-differences level,")
report_lines.append(f"  consistent with the cognitive load account in which the LPP")
report_lines.append(f"  effect reflects task demands rather than emotion regulation per se.")
report_lines.append("")
report_lines.append("=" * 70)

report_text = "\n".join(report_lines)
with open(os.path.join(RESULTS_DIR, 'brain_behavior_correlation_stats.txt'), 'w') as f:
    f.write(report_text)
print("  Saved stats report")

# ============================================================
# STEP 5: Figure
# ============================================================
print("\nStep 5: Creating figure...")

matplotlib.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 10,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

SCATTER_KWARGS = dict(
    s=28,
    alpha=0.55,
    edgecolors='white',
    linewidths=0.4,
    zorder=3,
)

COLORS = {
    'Pooled': '#404040',
    'Pleasant': '#1f77b4',
    'Unpleasant': '#d62728',
}

fig = plt.figure(figsize=(7.0, 6.5))
gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.35)

# Panel definitions: (panel_label, title, valence, beh_col, lpp_col, x_label, y_label)
panels = [
    ('A', 'Regulation range (pooled)', 'Pooled', 'beh_range', 'lpp_range',
     r'$\Delta$ Rating (Enh $-$ Sup)', r'$\Delta$ LPP (Enh $-$ Sup)'),
    ('B', 'Suppression effect (pooled)', 'Pooled', 'beh_suppress', 'lpp_suppress',
     r'$\Delta$ Rating (View $-$ Sup)', r'$\Delta$ LPP (View $-$ Sup)'),
    ('C', 'Regulation range (pleasant)', 'Pleasant', 'beh_range', 'lpp_range',
     r'$\Delta$ Rating (Enh $-$ Sup)', r'$\Delta$ LPP (Enh $-$ Sup)'),
    ('D', 'Regulation range (unpleasant)', 'Unpleasant', 'beh_range', 'lpp_range',
     r'$\Delta$ Rating (Enh $-$ Sup)', r'$\Delta$ LPP (Enh $-$ Sup)'),
]

for idx, (label, title, valence, beh_col, lpp_col, xlabel, ylabel) in enumerate(panels):
    ax = fig.add_subplot(gs[idx // 2, idx % 2])

    subset = all_diffs[all_diffs['valence'] == valence].dropna(subset=[beh_col, lpp_col])
    x = subset[beh_col].values
    y = subset[lpp_col].values
    color = COLORS[valence]

    # Get stats for this panel
    match = corr_df[(corr_df['Valence'] == valence)]
    if beh_col == 'beh_range':
        match = match[match['Contrast'] == 'Range']
    elif beh_col == 'beh_suppress':
        match = match[match['Contrast'] == 'Suppress']
    else:
        match = match[match['Contrast'] == 'Enhance']
    r_val = match.iloc[0]['r']
    p_val = match.iloc[0]['p']
    bf01 = match.iloc[0]['BF01']

    # Zero reference lines
    ax.axhline(0, color='grey', linewidth=0.6, linestyle='--', zorder=1)
    ax.axvline(0, color='grey', linewidth=0.6, linestyle='--', zorder=1)

    # Scatter
    ax.scatter(x, y, color=color, **SCATTER_KWARGS)

    # Regression line
    m, b = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 100)
    ls = '-' if p_val < 0.05 else '--'
    ax.plot(x_line, m * x_line + b, color=color, alpha=0.8, linewidth=1.5,
            linestyle=ls, zorder=2)

    # Symmetric axis ranges around zero
    x_abs = max(abs(x.min()), abs(x.max()))
    y_abs = max(abs(y.min()), abs(y.max()))
    x_pad = x_abs * 1.15
    y_pad = y_abs * 1.15
    ax.set_xlim(-x_pad, x_pad)
    ax.set_ylim(-y_pad, y_pad)

    # Stats annotation
    # Decide corner: check where data centroid is
    x_mean, y_mean = x.mean(), y.mean()
    if x_mean > 0 and y_mean > 0:
        tx, ty, ha, va = 0.03, 0.97, 'left', 'top'
    else:
        tx, ty, ha, va = 0.97, 0.97, 'right', 'top'

    stat_text = f"r = {r_val:.2f}, p = {p_val:.2f}\n$\\mathrm{{BF}}_{{01}}$ = {bf01:.1f}"
    ax.text(tx, ty, stat_text, transform=ax.transAxes, fontsize=9,
            verticalalignment=va, horizontalalignment=ha,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='none'))

    # Labels
    ax.set_xlabel(xlabel, fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.set_title(title, fontsize=11)

    # Panel label
    ax.text(-0.15, 1.08, label, transform=ax.transAxes, fontsize=13,
            fontweight='bold', va='top')

plt.savefig(os.path.join(FIGURES_DIR, 'brain_behavior_scatter.png'),
            dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("  Figure saved")

print("\n=== ANALYSIS COMPLETE ===")
print(f"  results/brain_behavior_correlation_stats.txt")
print(f"  results/brain_behavior_correlation_table.csv")
print(f"  results/brain_behavior_difference_scores.csv")
print(f"  figures/brain_behavior_scatter.png")
