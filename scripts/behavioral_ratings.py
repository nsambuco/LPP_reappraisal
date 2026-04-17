#!/usr/bin/env python3
"""
Figure: behavioral_ratings.png
Description: Bar plots and forest plot of subject-level emotion-intensity
             ratings by valence (Pleasant, Unpleasant) and instruction
             (Suppress / View / Enhance), plus paired-t effect sizes (d_z).
Required packages: numpy, pandas, scipy, pingouin, matplotlib
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.gridspec import GridSpecFromSubplotSpec
from scipy.stats import ttest_rel

# ============================================================
# PATHS (relative to this script)
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data', 'demo')
FIGURES_DIR = os.path.join(SCRIPT_DIR, '..', 'figures')
RESULTS_DIR = os.path.join(SCRIPT_DIR, '..', 'results')
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ============================================================
# STYLE
# ============================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 14,
    'axes.labelsize': 15,
    'axes.titlesize': 15,
    'xtick.labelsize': 13,
    'ytick.labelsize': 13,
    'legend.fontsize': 13,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
})

# ============================================================
# COLORS
# ============================================================
COLOR_NEU = '#2ca02c'
COLOR_PLS = '#1f77b4'
COLOR_UNP = '#d62728'

VAL_GRADIENT = {
    'Pleasant':   {'View': '#08519c', 'Enhance': '#3182bd', 'Suppress': '#9ecae1'},
    'Unpleasant': {'View': '#a50f15', 'Enhance': '#de2d26', 'Suppress': '#fcae91'},
}

# ============================================================
# HELPER FUNCTIONS
# ============================================================
def cohens_dz(diffs):
    return np.mean(diffs) / np.std(diffs, ddof=1)

def dz_ci(d, n):
    se = np.sqrt(1.0 / n + d**2 / (2.0 * n))
    return d - 1.96 * se, d + 1.96 * se

def paired_test(a, b):
    """Return dict with t, df, p, dz, ci_lo, ci_hi."""
    diffs = a - b
    n = len(diffs)
    t, p = ttest_rel(a, b)
    d = cohens_dz(diffs)
    lo, hi = dz_ci(d, n)
    return {'t': t, 'df': n - 1, 'p': p, 'dz': d, 'ci_lo': lo, 'ci_hi': hi, 'n': n}

def sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'n.s.'

def add_bracket(ax, x1, x2, y, h, text):
    ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], color='black', lw=0.8, clip_on=False)
    ax.text((x1 + x2) / 2, y + h, text, ha='center', va='bottom', fontsize=7, clip_on=False)

def panel_label(ax, letter, x=-0.08, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=18,
            fontweight='bold', ha='right', va='top')

def save_fig_all(fig, path_no_ext):
    """Save PNG only."""
    fig.savefig(f"{path_no_ext}.png", dpi=300, bbox_inches='tight')
    print(f"  Saved: {path_no_ext}.png")

def auto_ylim_int(means, sems):
    """Compute auto y-limits with 3-4 integer ticks, tight to data.
    Returns (ymin, ymax, ticks) where ticks is a list of integers."""
    import math
    data_lo = min(m - s for m, s in zip(means, sems))
    data_hi = max(m + s for m, s in zip(means, sems))

    # Floor/ceil to nearest integer, just hugging the data
    tick_lo = max(0, int(math.floor(data_lo)))
    tick_hi = int(math.ceil(data_hi)) + 1  # one integer above top error bar

    # Pick integer step so we get 3-4 ticks
    raw_range = tick_hi - tick_lo
    if raw_range <= 3:
        step = 1
    elif raw_range <= 6:
        step = 2
    else:
        step = max(1, int(math.ceil(raw_range / 4)))

    ticks = list(range(tick_lo, tick_hi + 1, step))
    # Ensure we have at least 3 ticks
    while len(ticks) < 3 and ticks[-1] + step <= 7:
        ticks.append(ticks[-1] + step)
    # Trim to max 4
    if len(ticks) > 4:
        ticks = ticks[:4]

    return tick_lo, ticks[-1], ticks

# ============================================================
# STEP 1 — LOAD AND FILTER DATA
# ============================================================
print("=" * 70)
print("STEP 1: Load and filter data")
print("=" * 70)

# --- final sample IDs ---
ids = pd.read_csv(os.path.join(DATA_DIR, 'demo_final_sample_107_IDs.csv'))
ids.columns = ids.columns.str.strip()
ids['cohort'] = ids['cohort'].astype(str).str.strip()
ids['subject_id'] = pd.to_numeric(ids['subject_id'].astype(str).str.strip(), errors='coerce')
ids = ids.dropna(subset=['subject_id'])
ids['subject_id'] = ids['subject_id'].astype(int)

a1_ids = set(ids.loc[ids['cohort'] == 'Appraise1', 'subject_id'] - 290000)
a2_base_ids = set(ids.loc[ids['cohort'] == 'Appraise2', 'subject_id'] - 293000)
a2_base_ids = {x for x in a2_base_ids if 0 < x < 1000}

print(f"  Appraise1 target IDs: {len(a1_ids)}")
print(f"  Appraise2 target IDs: {len(a2_base_ids)}")

# --- Appraise1 ratings ---
r1 = pd.read_csv(os.path.join(DATA_DIR, 'demo_Appraise1_ratings.csv'))
r1 = r1[r1['Subject'].isin(a1_ids)]
r1 = r1.dropna(subset=['RateEmotion.RESP'])
r1['Instruction'] = r1['instruclist'].map({
    'view.bmp': 'View', 'enhance.bmp': 'Enhance', 'suppress.bmp': 'Suppress'})
r1['Arousal'] = r1['category'].map({'H': 'High', 'L': 'Low'})
r1['ValenceLabel'] = r1['Valence'].map({
    'PLE': 'Pleasant', 'UNP': 'Unpleasant', 'NEU': 'Neutral', 'CIG': 'Cigarette'})
r1 = r1.dropna(subset=['Instruction', 'ValenceLabel'])
r1 = r1.rename(columns={'RateEmotion.RESP': 'Rating'})
print(f"  Appraise1: {r1['Subject'].nunique()} subjects, {len(r1)} trials")

# --- Appraise2 ratings ---
r2 = pd.read_csv(os.path.join(DATA_DIR, 'demo_Appraise2_ratings.csv'))
r2['Subject'] = r2['Subject'].apply(lambda x: x - 3000 if x >= 3000 else x)
r2 = r2[r2['Subject'].isin(a2_base_ids)]
r2 = r2.dropna(subset=['RateEmotion.RESP'])
r2['Instruction'] = r2['instruclist'].map({
    'view.bmp': 'View', 'enhance.bmp': 'Enhance', 'suppress.bmp': 'Suppress'})
r2['Arousal'] = r2['category'].map({'H': 'High', 'L': 'Low'})
r2['ValenceLabel'] = r2['Valence'].map({
    'PLE': 'Pleasant', 'UNP': 'Unpleasant', 'NEU': 'Neutral', 'CIG': 'Cigarette'})
r2 = r2.dropna(subset=['Instruction', 'ValenceLabel'])
r2 = r2.rename(columns={'RateEmotion.RESP': 'Rating'})
r2['Subject'] = r2['Subject'] + 900000
print(f"  Appraise2: {r2['Subject'].nunique()} subjects, {len(r2)} trials")

# --- Combine ---
keep = ['Subject', 'Instruction', 'Arousal', 'ValenceLabel', 'Rating']
df = pd.concat([r1[keep], r2[keep]], ignore_index=True)
print(f"  Combined: {df['Subject'].nunique()} subjects, {len(df)} trials")

# ============================================================
# STEP 2 — SUBJECT-LEVEL MEANS
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: Compute subject-level means")
print("=" * 70)

# Top-row: collapse across arousal, include NEU
top_vals = ['Pleasant', 'Unpleasant', 'Neutral']
df_top = df[df['ValenceLabel'].isin(top_vals)]
subj_top = df_top.groupby(['Subject', 'ValenceLabel', 'Instruction'])['Rating'].mean().reset_index()
print(f"  Top-row means: {len(subj_top)} rows")

# Bottom-row: by arousal, only PLE & UNP
bot_vals = ['Pleasant', 'Unpleasant']
df_bot = df[df['ValenceLabel'].isin(bot_vals)]
subj_bot = df_bot.groupby(['Subject', 'ValenceLabel', 'Arousal', 'Instruction'])['Rating'].mean().reset_index()
print(f"  Bottom-row means: {len(subj_bot)} rows")

# ============================================================
# STEP 3 — STATISTICAL TESTS
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: Statistical tests")
print("=" * 70)

import pingouin as pg

results_all = []

def run_test(label, df_wide, col_a, col_b):
    common = df_wide[[col_a, col_b]].dropna()
    r = paired_test(common[col_a].values, common[col_b].values)
    r['label'] = label
    r['stars'] = sig_stars(r['p'])
    results_all.append(r)
    return r

# --- Panel A: Emotion effect (View only) ---
view = subj_top[subj_top['Instruction'] == 'View'].pivot(
    index='Subject', columns='ValenceLabel', values='Rating')

run_test('Pls vs Neu (View)', view, 'Pleasant', 'Neutral')
run_test('Unp vs Neu (View)', view, 'Unpleasant', 'Neutral')
run_test('Unp vs Pls (View)', view, 'Unpleasant', 'Pleasant')

# --- Panel B: Instruction effects (collapsed across arousal) ---
for val in ['Pleasant', 'Unpleasant']:
    vdf = subj_top[subj_top['ValenceLabel'] == val].pivot(
        index='Subject', columns='Instruction', values='Rating')
    short = val[:3]
    run_test(f'{short}: Enh vs View', vdf, 'Enhance', 'View')
    run_test(f'{short}: Sup vs View', vdf, 'Suppress', 'View')
    run_test(f'{short}: Enh vs Sup',  vdf, 'Enhance', 'Suppress')

# Collapsed across both valences
both = subj_top[subj_top['ValenceLabel'].isin(['Pleasant', 'Unpleasant'])]
both_means = both.groupby(['Subject', 'Instruction'])['Rating'].mean().reset_index()
bpiv = both_means.pivot(index='Subject', columns='Instruction', values='Rating')
run_test('Collapsed: Enh vs View', bpiv, 'Enhance', 'View')
run_test('Collapsed: Sup vs View', bpiv, 'Suppress', 'View')
run_test('Collapsed: Enh vs Sup',  bpiv, 'Enhance', 'Suppress')

# --- Panels D-E (now Figure 2): Arousal × Instruction ---
arousal_results = []
for val in ['Pleasant', 'Unpleasant']:
    short = 'Ple' if val == 'Pleasant' else 'Unp'
    for aro in ['High', 'Low']:
        adf = subj_bot[(subj_bot['ValenceLabel'] == val) & (subj_bot['Arousal'] == aro)]
        apiv = adf.pivot(index='Subject', columns='Instruction', values='Rating')
        for c_a, c_b, lbl in [('Enhance', 'View', 'Enh vs View'),
                                ('Suppress', 'View', 'Sup vs View'),
                                ('Enhance', 'Suppress', 'Enh vs Sup')]:
            tag = f'{short} {aro}: {lbl}'
            r = run_test(tag, apiv, c_a, c_b)
            arousal_results.append({**r, 'valence': val, 'arousal': aro, 'contrast': lbl})

# --- Print post-hoc table ---
print(f"\n{'Contrast':<30s} {'t':>8s} {'df':>4s} {'p':>10s} {'d_z':>7s} {'95% CI':>16s} {'sig':>5s}")
print("-" * 85)
for r in results_all:
    ci_str = f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
    print(f"{r['label']:<30s} {r['t']:>8.3f} {r['df']:>4d} {r['p']:>10.6f} {r['dz']:>7.3f} {ci_str:>16s} {r['stars']:>5s}")

# ============================================================
# FIGURE 1: Panels A (Instruction Effects) and B (Forest Plot)
# ============================================================
print("\n" + "=" * 70)
print("STEP 4a: Generate Figure 1 (Panels A, B)")
print("=" * 70)

# --- Bar order: Suppress, View, Enhance ---
INSTR_ORDER = ['Suppress', 'View', 'Enhance']
INSTR_SHORT = ['Suppress', 'View', 'Enhance']

fig1 = plt.figure(figsize=(14, 6))
gs_top = gridspec.GridSpec(1, 2, figure=fig1,
                           left=0.06, right=0.97, top=0.85, bottom=0.10,
                           width_ratios=[1.2, 1.3],
                           wspace=0.7)

# ---------------------------------------------------------------
# PANEL A — Instruction Effects (S V E order)
# ---------------------------------------------------------------
gs_a = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_top[0, 0], wspace=0.25)

for vi, (val, short) in enumerate([('Pleasant', 'Ple'), ('Unpleasant', 'Unp')]):
    ax_a = fig1.add_subplot(gs_a[0, vi])
    vdf = subj_top[subj_top['ValenceLabel'] == val].pivot(
        index='Subject', columns='Instruction', values='Rating')
    x_a = np.arange(3)
    means_a = [vdf[ins].mean() for ins in INSTR_ORDER]
    sems_a = [vdf[ins].std() / np.sqrt(vdf[ins].count()) for ins in INSTR_ORDER]
    colors_a = [VAL_GRADIENT[val][ins] for ins in INSTR_ORDER]

    ax_a.bar(x_a, means_a, color=colors_a, edgecolor='black', linewidth=0.5, width=0.65)
    ax_a.errorbar(x_a, means_a, yerr=sems_a, fmt='none', ecolor='black', capsize=3, lw=0.8)
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(INSTR_SHORT)
    title_color = COLOR_PLS if val == 'Pleasant' else COLOR_UNP
    ax_a.set_title(val, fontweight='bold', color=title_color)

    # Fixed y-axis: 4 to 5.5 in steps of 0.5
    ax_a.set_ylim(4, 5.5)
    ax_a.set_yticks([4, 4.5, 5, 5.5])

    if vi == 0:
        ax_a.set_ylabel('Emotional Intensity')
        panel_label(ax_a, 'A')

# ---------------------------------------------------------------
# PANEL B — Forest Plot
# ---------------------------------------------------------------
ax_b = fig1.add_subplot(gs_top[0, 1])

forest_sections = [
    ('Emotion (View condition)', [
        ('Pls vs Neu (View)',),
        ('Unp vs Neu (View)',),
    ]),
    ('Instruction (Pleasant)', [
        ('Ple: Enh vs View',),
        ('Ple: Sup vs View',),
        ('Ple: Enh vs Sup',),
    ]),
    ('Instruction (Unpleasant)', [
        ('Unp: Enh vs View',),
        ('Unp: Sup vs View',),
        ('Unp: Enh vs Sup',),
    ]),
    ('Instruction (Collapsed)', [
        ('Collapsed: Enh vs View',),
        ('Collapsed: Sup vs View',),
        ('Collapsed: Enh vs Sup',),
    ]),
]

display_labels_c = {
    'Pls vs Neu (View)': 'Pls vs Neu',
    'Unp vs Neu (View)': 'Unp vs Neu',
    'Ple: Enh vs View': 'Enh vs View',
    'Ple: Sup vs View': 'Sup vs View',
    'Ple: Enh vs Sup': 'Enh vs Sup',
    'Unp: Enh vs View': 'Enh vs View',
    'Unp: Sup vs View': 'Sup vs View',
    'Unp: Enh vs Sup': 'Enh vs Sup',
    'Collapsed: Enh vs View': 'Enh vs View',
    'Collapsed: Sup vs View': 'Sup vs View',
    'Collapsed: Enh vs Sup': 'Enh vs Sup',
}

y_pos = 0
y_labels = []
y_coords = []
for section_title, items in reversed(forest_sections):
    for (lbl,) in reversed(items):
        r = next(x for x in results_all if x['label'] == lbl)
        ax_b.plot([r['ci_lo'], r['ci_hi']], [y_pos, y_pos], color='black', lw=1.0)
        ax_b.plot(r['dz'], y_pos, 'ko', markersize=4)
        y_labels.append(display_labels_c.get(lbl, lbl))
        y_coords.append(y_pos)
        y_pos += 1
    y_labels.append(section_title)
    y_coords.append(y_pos)
    y_pos += 0.6

ax_b.axvspan(-0.2, 0.2, color='lightgrey', alpha=0.4, zorder=0)
ax_b.axvline(0, color='grey', ls='--', lw=0.6)

ax_b.set_yticks(y_coords)
ax_b.set_yticklabels(y_labels, fontsize=12)
for i, lbl in enumerate(y_labels):
    if lbl in [s[0] for s in forest_sections]:
        ax_b.get_yticklabels()[i].set_fontweight('bold')

ax_b.set_xlabel("Cohen's d_z")
ax_b.set_xlim(-0.8, 1.3)
panel_label(ax_b, 'B', x=-0.12)

out1 = os.path.join(FIGURES_DIR, 'behavioral_ratings')
save_fig_all(fig1, out1)
plt.close(fig1)

# ============================================================
# FIGURE 2: Panels A, B, C (was bottom row D, E, F)
# ============================================================
print("\n" + "=" * 70)
print("STEP 4b: Generate Figure 2 (Panels A, B, C — Arousal)")
print("=" * 70)

fig2 = plt.figure(figsize=(20, 6))
gs_bot = gridspec.GridSpec(1, 3, figure=fig2,
                           left=0.05, right=0.97, top=0.88, bottom=0.15,
                           width_ratios=[1.0, 1.0, 1.2],
                           wspace=0.55)

de_bar_width = 0.55

for val, gs_slot, new_panel_lbl, title_color, short_prefix in [
    ('Unpleasant', gs_bot[0, 0], 'A', COLOR_UNP, 'Unp'),
    ('Pleasant',   gs_bot[0, 1], 'B', COLOR_PLS, 'Ple'),
]:
    gs_de = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_slot, wspace=0.45)

    for ai, aro in enumerate(['High', 'Low']):
        ax_de = fig2.add_subplot(gs_de[0, ai])
        adf = subj_bot[(subj_bot['ValenceLabel'] == val) & (subj_bot['Arousal'] == aro)]
        apiv = adf.pivot(index='Subject', columns='Instruction', values='Rating')

        x_de = np.arange(3)
        means_de = [apiv[ins].mean() for ins in INSTR_ORDER]
        sems_de = [apiv[ins].std() / np.sqrt(apiv[ins].count()) for ins in INSTR_ORDER]
        colors_de = [VAL_GRADIENT[val][ins] for ins in INSTR_ORDER]

        ax_de.bar(x_de, means_de, color=colors_de, edgecolor='black',
                  linewidth=0.5, width=de_bar_width)
        ax_de.errorbar(x_de, means_de, yerr=sems_de, fmt='none',
                       ecolor='black', capsize=3, lw=0.8)
        ax_de.set_xticks(x_de)
        ax_de.set_xticklabels(INSTR_SHORT, rotation=30, ha='right')

        # Y-axis: 3.5 to 6 in steps of 0.5
        ax_de.set_ylim(3.5, 6)
        ax_de.set_yticks([3.5, 4, 4.5, 5, 5.5, 6])

        ax_de.set_title(f'{aro} Arousal', fontweight='bold', color=title_color,
                        fontsize=13)

        if ai == 0:
            ax_de.set_ylabel('Emotional Intensity')
            panel_label(ax_de, new_panel_lbl)

# ---------------------------------------------------------------
# PANEL C — Forest Plot: Arousal-Specific Effect Sizes
# ---------------------------------------------------------------
ax_f = fig2.add_subplot(gs_bot[0, 2])

forest_f_sections = [
    ('Pleasant \u2014 High', COLOR_PLS, [
        ('Ple High: Enh vs View',), ('Ple High: Sup vs View',), ('Ple High: Enh vs Sup',)]),
    ('Pleasant \u2014 Low', COLOR_PLS, [
        ('Ple Low: Enh vs View',), ('Ple Low: Sup vs View',), ('Ple Low: Enh vs Sup',)]),
    ('Unpleasant \u2014 High', COLOR_UNP, [
        ('Unp High: Enh vs View',), ('Unp High: Sup vs View',), ('Unp High: Enh vs Sup',)]),
    ('Unpleasant \u2014 Low', COLOR_UNP, [
        ('Unp Low: Enh vs View',), ('Unp Low: Sup vs View',), ('Unp Low: Enh vs Sup',)]),
]

display_labels = {
    'Ple High: Enh vs View': 'Enh vs View',
    'Ple High: Sup vs View': 'Sup vs View',
    'Ple High: Enh vs Sup':  'Enh vs Sup',
    'Ple Low: Enh vs View':  'Enh vs View',
    'Ple Low: Sup vs View':  'Sup vs View',
    'Ple Low: Enh vs Sup':   'Enh vs Sup',
    'Unp High: Enh vs View': 'Enh vs View',
    'Unp High: Sup vs View': 'Sup vs View',
    'Unp High: Enh vs Sup':  'Enh vs Sup',
    'Unp Low: Enh vs View':  'Enh vs View',
    'Unp Low: Sup vs View':  'Sup vs View',
    'Unp Low: Enh vs Sup':   'Enh vs Sup',
}

y_pos_f = 0
y_labels_f = []
y_coords_f = []
y_colors_f = []

for section_title, sec_color, items in reversed(forest_f_sections):
    for (lbl,) in reversed(items):
        r = next(x for x in results_all if x['label'] == lbl)
        ax_f.plot([r['ci_lo'], r['ci_hi']], [y_pos_f, y_pos_f], color=sec_color, lw=1.0)
        ax_f.plot(r['dz'], y_pos_f, 'o', color=sec_color, markersize=4.5,
                  markeredgecolor='black', markeredgewidth=0.4)
        y_labels_f.append(display_labels.get(lbl, lbl))
        y_coords_f.append(y_pos_f)
        y_colors_f.append('black')
        y_pos_f += 1
    y_labels_f.append(section_title)
    y_coords_f.append(y_pos_f)
    y_colors_f.append(sec_color)
    y_pos_f += 0.6

ax_f.axvspan(-0.2, 0.2, color='lightgrey', alpha=0.4, zorder=0)
ax_f.axvline(0, color='grey', ls='--', lw=0.6)

ax_f.set_yticks(y_coords_f)
ax_f.set_yticklabels(y_labels_f, fontsize=12)
for i, (lbl, col) in enumerate(zip(y_labels_f, y_colors_f)):
    section_titles = [s[0] for s in forest_f_sections]
    if lbl in section_titles:
        ax_f.get_yticklabels()[i].set_fontweight('bold')
        ax_f.get_yticklabels()[i].set_color(col)

ax_f.set_xlabel("Cohen's d_z")
ax_f.set_xlim(-1.0, 1.5)
panel_label(ax_f, 'C', x=-0.12)

out2 = os.path.join(FIGURES_DIR, 'fig_behavioral_ratings_2')
save_fig_all(fig2, out2)
plt.close(fig2)

print("\n=== DONE ===")
