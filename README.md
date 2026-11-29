# Evaluating Reliability of Purchase Prediction Models under Missing Features

CS 6375 Machine Learning course project, Abhijith Utla.

## Overview

Do purchase prediction models keep their performance and ranking when behavioral features are missing at prediction time? On the UCI Online Shoppers dataset, a dummy baseline, L2 logistic regression (LR), random forest (RF) and XGBoost (XGB) are trained on complete data. Test inputs are then hidden by random masking (5–40%) or by removing a feature group, without PageValues (primary) and with it. The main metric is average precision (AP).

## Main findings

- AP estimates fell as random masking increased. With PageValues, LR lost 21.0% of its clean AP at 40% masking, RF 44.2% and XGB 41.8%.
- The primary hypothesis (ranking without PageValues persists) was not supported: one of eight eligible comparisons stayed resolved. This shows neither reversal nor equivalence.
- Removing PageValues after training left RF and XGB 0.155 and 0.141 AP below models trained without it. The LR difference was inconclusive against the 0.05 margin. This does not show target leakage.
- Ordering depended on the fill method: at 20% masking with PageValues, LR led under mean filling and trailed under median filling (point estimates).
- When bounce and exit rates were removed, XGB recall at its fixed threshold fell from 57.59% to 2.09%, while accuracy rose from 76.28% to 84.35%.

## Installation

Tested with Python 3.10.0 on macOS 26.7 (Apple M3). Other systems and Python versions are untested. On macOS, XGBoost needs the OpenMP runtime.

```bash
brew install libomp
git clone https://github.com/Abhijith-utla/purchase-prediction-robustness.git
cd purchase-prediction-robustness
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Source: [UCI dataset 468](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar and Kastro, 2018, doi:10.24432/C5F88Q), licensed CC BY 4.0. The dataset is not stored here.

```bash
python scripts/get_data.py
```

This saves `data/raw/online_shoppers_intention.csv` after checking its columns, 12,330 rows and SHA-256 `b3055ee355f59134d851d32641183cb4a8b45def7124d2f50442a042f358e0d9`. For a manual download, add `--from-file <csv-or-zip>`.

## Reproducing the results

### A. Tables and figures from saved results (a few seconds, no data needed)

```bash
python scripts/reproduce_report.py
```

Checks code and result hashes, writes the report's 13 tables and 2 figures (numbered as in the report) to `outputs/report/`, and compares them with `results/published/`. It does **not** retrain or re-evaluate models.

### B. Full experiment from the public data (estimated 30 minutes)

```bash
python scripts/get_data.py
python scripts/replicate.py --workers 6
```

Rebuilds the original split (checked against recorded hashes), runs selection, nested cross-validation and refits (2,166 experiments), locks the pipelines, writes and commits 1,440 prediction files, scores them once and rebuilds tables and figures in `replication/outputs/`, printing differences from published values. `--stop-after develop` skips test evaluation.

Estimate from the original run (8-core M3, 16 GB): development 22 minutes, prediction 1, scoring 5.

**Status:** workflow B has run end to end on synthetic data only. It is separate from the original one-time evaluation, whose held-out files are not distributed.

### Tests

```bash
python scripts/run_tests.py
```

Tests use synthetic data (four to six minutes). One check of the installed-package record is expected to fail outside the original development environment.

## Experimental configuration

- Seed 42: split, development folds, hyperparameter search, models and masks.
- Ten mask draws (indices 0–9) per masking level, shared by all models.
- Stratified, duplicate-grouped 80/20 split; five development folds; nested cross-validation (five outer, four inner).
- 12 configurations per learned model; fixed F1-maximizing thresholds from development predictions.
- 5,000 grouped bootstrap resamples; weight seed 1 and mask-draw seed 1. Practical margins: 0.02 AP between models, 0.05 AP for PageValues.
- Versions: Python 3.10.0, NumPy 2.1.3, pandas 2.3.3, SciPy 1.15.3, scikit-learn 1.7.2, XGBoost 3.2.0, Matplotlib 3.10.7, joblib 1.5.2.

## Repository structure

```text
configs/     search space, masking and statistics settings
src/         ospi_pipeline.py (preprocessing, models), ospi_corruption.py (masking),
             ospi_stats.py (AP, bootstrap, tests), ospi_analysis.py (held-out evaluation)
scripts/     commands described above
tools/       original pipeline steps, called by scripts/replicate.py
tests/       synthetic-data tests
data/        split manifest (no labels); raw data goes here
results/     saved results; published/ holds the report's tables and figures
phases/      frozen protocol, analysis rules and execution lock
registers/   decision records checked by the lock
references/  bibliography
```

## Limitations and attribution

- One dataset, split and training seed; simulated test-time missingness.
- Checked on one computer. Fitted models and predictions are not included.
- Held-out metrics were not independently recomputed.
- Before the split, an editor assistant's log captured the raw file; it was deleted, and whether it left the computer is unknown.

Built with the libraries listed above. Bibliography: `references/references.bib`.

**AI assistance:** ChatGPT helped with prior research, experiment ideas and report wording. A deep-research tool informed early planning. Claude Code drafted research notes, protocol and statistical plan, wrote code and tests, ran experiments and analyses, and produced tables, figures and documentation, including this README. Gemini Code Assist was active in the editor early on. The author set the question and scope, approved each stage, held the test data and ran the final evaluation.
