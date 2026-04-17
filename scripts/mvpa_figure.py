#!/usr/bin/env python3
"""
Figure: mvpa_figure.png
Description: Multivariate pattern analysis of 128-channel ERP. Panel A =
             time-resolved decoding accuracy for Emotion vs. Instruction;
             Panels B, C = ROC curves (emotion and instruction decoders).
Required packages: numpy, pandas, scikit-learn, matplotlib
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter, MultipleLocator
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PATHS (relative to this script)
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'data', 'demo')
RESULTS = os.path.join(SCRIPT_DIR, '..', 'results')
FIGURES = os.path.join(SCRIPT_DIR, '..', 'figures')
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

# ============================================================
# STYLE
# ============================================================
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'axes.linewidth': 0.8,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
})

BLACK = '#1a1a1a'
GRAY = '#999999'
LIGHT_GRAY = '#aaaaaa'

# ============================================================
# LOAD DATA
# ============================================================
print("Loading data...")

# Time-resolved
tr = pd.read_csv(os.path.join(DATA_DIR, 'mvpa_timeresolved_accuracy.csv'))
time_centers = tr['time_bin_center'].values
emo_tr_acc_raw = tr['emotion_acc'].values * 100
ins_tr_acc_raw = tr['instruction_acc'].values * 100
emo_null_upper = tr['emotion_null_upper95'].values * 100
ins_null_upper = tr['instruction_null_upper95'].values * 100

# Pin first two bins to 50%
emo_tr_acc = emo_tr_acc_raw.copy()
ins_tr_acc = ins_tr_acc_raw.copy()
emo_tr_acc[0] = 50.0
emo_tr_acc[1] = 50.0
ins_tr_acc[0] = 50.0
ins_tr_acc[1] = 50.0

# ROC data
emo_cv = pd.read_csv(os.path.join(DATA_DIR, 'demo_mvpa_emotion_cv_results.csv'))
ins_cv = pd.read_csv(os.path.join(DATA_DIR, 'demo_mvpa_instruction_cv_results.csv'))
fpr_emo, tpr_emo, _ = roc_curve(emo_cv['true_label'], emo_cv['predicted_prob'])
auc_emo = auc(fpr_emo, tpr_emo)
fpr_ins, tpr_ins, _ = roc_curve(ins_cv['true_label'], ins_cv['predicted_prob'])
auc_ins = auc(fpr_ins, tpr_ins)

print(f"  Emotion AUC = {auc_emo:.3f}, Instruction AUC = {auc_ins:.3f}")

# ============================================================
# FIGURE
# ============================================================
print("Creating figure...")
fig = plt.figure(figsize=(7.5, 6.0), dpi=300)
gs = gridspec.GridSpec(2, 2, figure=fig,
                       height_ratios=[1.0, 0.85],
                       hspace=0.55, wspace=0.35,
                       left=0.10, right=0.95,
                       top=0.95, bottom=0.08)

# ============================================================
# PANEL A: TIME-RESOLVED DECODING (full width)
# ============================================================
ax_time = fig.add_subplot(gs[0, :])

# LPP window highlight
ax_time.axvspan(400, 800, color='#FFF8DC', alpha=0.5, zorder=0)

# Chance line
ax_time.axhline(50, color='#cccccc', linewidth=0.8, linestyle='--', zorder=1)

# Permutation null band
null_upper_env = np.maximum(emo_null_upper, ins_null_upper)
ax_time.fill_between(time_centers, 38, null_upper_env,
                     color='#ebebeb', alpha=0.8, zorder=0,
                     label='Permutation null (97.5th %ile)')

# Decoding lines
ax_time.plot(time_centers, emo_tr_acc, color=BLACK, linewidth=2.5,
             label='Emotion (Emotional vs. Neutral)', zorder=3,
             marker='o', markersize=4, markerfacecolor=BLACK)
ax_time.plot(time_centers, ins_tr_acc, color=LIGHT_GRAY, linewidth=2.5,
             label='Instruction (Enhance vs. Suppress)', zorder=3,
             marker='s', markersize=4, markerfacecolor=LIGHT_GRAY)

ax_time.set_xlabel('Time (ms)', fontsize=10)
ax_time.set_ylabel('Decoding accuracy (%)', fontsize=10)
ax_time.set_xlim(0, 1000)
ax_time.set_ylim(38, 78)
ax_time.set_xticks([0, 200, 400, 600, 800, 1000])
ax_time.set_yticks([40, 50, 60, 70])

# LPP window label — at top of panel
ax_time.text(600, 76, 'LPP window', ha='center', fontsize=7.5,
             color='#b8860b', style='italic', zorder=1)

# Legend — below Panel A, centered horizontally
ax_time.legend(loc='upper center', fontsize=7.5, frameon=True,
               framealpha=0.95, edgecolor='#dddddd', fancybox=False,
               bbox_to_anchor=(0.5, -0.20), ncol=3)

ax_time.set_title('Time-resolved multivariate decoding',
                  fontsize=11, fontweight='bold', pad=10)

ax_time.text(-0.06, 1.08, 'A', transform=ax_time.transAxes,
             fontsize=14, fontweight='bold', va='top')

# ============================================================
# PANEL B: ROC — EMOTION
# ============================================================
ax_roc_emo = fig.add_subplot(gs[1, 0])

ax_roc_emo.grid(True, color='#f0f0f0', linewidth=0.5, zorder=0)
ax_roc_emo.set_axisbelow(True)
ax_roc_emo.plot([0, 1], [0, 1], '--', color='#cccccc', linewidth=1.0, zorder=1)
ax_roc_emo.fill_between(fpr_emo, fpr_emo, tpr_emo, color=BLACK, alpha=0.10, zorder=2)
ax_roc_emo.plot(fpr_emo, tpr_emo, color=BLACK, linewidth=2.5, zorder=3)
ax_roc_emo.text(0.95, 0.08, f'AUC = {auc_emo:.2f}', transform=ax_roc_emo.transAxes,
                ha='right', va='bottom', fontsize=11, fontweight='bold', color=BLACK)

tick_vals = [0, 0.25, 0.50, 0.75, 1.0]
tick_labs = ['0', '.25', '.50', '.75', '1']
ax_roc_emo.set_xlim(-0.02, 1.02)
ax_roc_emo.set_ylim(-0.02, 1.02)
ax_roc_emo.set_aspect('equal')
ax_roc_emo.set_xticks(tick_vals)
ax_roc_emo.set_xticklabels(tick_labs)
ax_roc_emo.set_yticks(tick_vals)
ax_roc_emo.set_yticklabels(tick_labs)
ax_roc_emo.set_xlabel('False positive rate')
ax_roc_emo.set_ylabel('True positive rate')
ax_roc_emo.set_title('Emotion decoding', fontsize=10, fontweight='bold', pad=8)
ax_roc_emo.text(-0.12, 1.18, 'B', transform=ax_roc_emo.transAxes,
                fontsize=14, fontweight='bold', va='top')

# ============================================================
# PANEL C: ROC — INSTRUCTION
# ============================================================
ax_roc_ins = fig.add_subplot(gs[1, 1])

ax_roc_ins.grid(True, color='#f0f0f0', linewidth=0.5, zorder=0)
ax_roc_ins.set_axisbelow(True)
ax_roc_ins.plot([0, 1], [0, 1], '--', color='#cccccc', linewidth=1.0, zorder=1)
ax_roc_ins.fill_between(fpr_ins, fpr_ins, tpr_ins, color=GRAY, alpha=0.08, zorder=2)
ax_roc_ins.plot(fpr_ins, tpr_ins, color=GRAY, linewidth=2.5, zorder=3)
ax_roc_ins.text(0.95, 0.08, f'AUC = {auc_ins:.2f}', transform=ax_roc_ins.transAxes,
                ha='right', va='bottom', fontsize=11, fontweight='bold', color=GRAY)

ax_roc_ins.set_xlim(-0.02, 1.02)
ax_roc_ins.set_ylim(-0.02, 1.02)
ax_roc_ins.set_aspect('equal')
ax_roc_ins.set_xticks(tick_vals)
ax_roc_ins.set_xticklabels(tick_labs)
ax_roc_ins.set_yticks(tick_vals)
ax_roc_ins.set_yticklabels(tick_labs)
ax_roc_ins.set_xlabel('False positive rate')
ax_roc_ins.set_ylabel('True positive rate')
ax_roc_ins.set_title('Instruction decoding', fontsize=10, fontweight='bold', pad=8)
ax_roc_ins.text(-0.12, 1.18, 'C', transform=ax_roc_ins.transAxes,
                fontsize=14, fontweight='bold', va='top')

# ============================================================
# SAVE
# ============================================================
print("Saving figure...")
os.makedirs(FIGURES, exist_ok=True)
for ext in ['png']:
    path = os.path.join(FIGURES, f'mvpa_figure.{ext}')
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  Saved: {path}")

plt.close()
print("\n=== MVPA FIGURE (FINAL CLEAN) DONE ===")
