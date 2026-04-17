# Emotion regulation or dual task? Disassociation of neural and behavioral measures <img width="468" height="76" alt="image" src="https://github.com/user-attachments/assets/1918faad-2f2b-4db6-bcf9-adec8dadb003" />
 — Analysis code

## Description

This repository contains the analysis and figure-generation code for a study
of cognitive reappraisal in 107 adult participants combining behavioural
emotion-intensity ratings with 128-channel EEG recordings. Participants
viewed emotional pictures under three instructions (*View*, *Enhance*,
*Suppress*) and rated their experienced emotion on each trial. The
late-positive potential (LPP; 400–800 ms post-stimulus) over centro-parietal
electrodes was the primary neural measure. Analyses include classical
paired-t / Cohen's *d* effect sizes, Bayesian model comparison
(reappraisal-specific vs. cognitive-load accounts), sequential Bayes-factor
robustness curves, bootstrap effect-size distributions, and a multivariate
pattern analysis (MVPA) of the ERP evidence for emotion vs. instruction
decoding. A synthetic demo dataset is bundled under `data/demo/` so the
code can be verified end-to-end without access to the identifiable source
data; the full dataset is available from the authors upon
request.

## Requirements

Python 3.10+ and the following packages (versions tested in this repo):

| Package      | Version |
|--------------|---------|
| numpy        | 2.2.6   |
| pandas       | 2.3.3   |
| scipy        | 1.15.3  |
| scikit-learn | 1.7.2   |
| matplotlib   | 3.10.8  |
| mne          | 1.12.0  |
| pingouin     | 0.6.1   |
| python-docx  | 1.x     |

Install with:

```
pip install numpy pandas scipy scikit-learn matplotlib mne pingouin python-docx
```

## Figures

Run any of the four scripts in `scripts/` from the repository root (they
resolve paths relative to `__file__`, so the working directory does not
matter).

| Script | Figure(s) produced | One-line description |
|---|---|---|
| `scripts/generate_figures.py` | `figures/emotion_effect.png` | Grand-average waveforms, topomaps, and LPP bars separating emotional and neutral pictures across the three instructions. |
| `scripts/generate_figures.py` | `figures/reappraisal_model.png` | Bayesian model comparison: reappraisal-specific vs. cognitive-load accounts of the LPP modulation. |
| `scripts/generate_figures.py` | `figures/robustness.png` | Sequential BF curves and bootstrap Cohen's *d* distributions for the key contrasts. |
| `scripts/behavioral_ratings.py` | `figures/behavioral_ratings.png` | Subject-level emotion-intensity ratings by valence × instruction with a Cohen's d_z forest plot. |
| `scripts/brain_behavior_correlation.py` | `figures/brain_behavior_scatter.png` | Scatterplots relating individual differences in behavioral regulation to LPP modulation, with BF01 annotations. |
| `scripts/mvpa_figure.py` | `figures/mvpa_figure.png` | Time-resolved multivariate decoding of emotion and instruction, plus ROC curves for the two classifiers. |

## Data

All input files live under `data/demo/`. File naming follows two
conventions:

- `demo_<name>.csv` — **synthetic** stand-ins for participant-level data
  (trial-level ratings, subject-level LPP means, MVPA cross-validation
  outputs, subject-ID rosters). Every row is randomly generated under a
  fixed seed (`numpy.random.default_rng(42)`) and contains no real
  participant information. These are included only so the code can be run
  end-to-end for pipeline verification — the resulting figures should not
  be interpreted as reflecting the published results.
- `<name>.csv` / `<name>.txt` — **aggregate** summary tables (grand-average
  waveforms, topomap means, pairwise statistics, bootstrap summaries, Bayes
  factors). These are already anonymised at the point of aggregation and
  are copied verbatim from the manuscript pipeline.

Raw EEG recordings, identifiable rosters, demographic files, and any Excel
workbooks from the original pipeline are deliberately excluded.

## Citation

> Sambuco et al. (in preparation).

