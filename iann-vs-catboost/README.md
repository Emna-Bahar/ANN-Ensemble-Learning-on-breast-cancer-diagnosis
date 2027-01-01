# IANN vs CatBoost on Breast Cancer Diagnosis (WDBC)

Project 1, ANN & Advanced Classification (ESPRIT).

Reproduction of Rahman et al. (2021), *PeerJ Computer Science* 7:e344 (https://doi.org/10.7717/peerj-cs.344), and comparison of the paper's neural network (IANN) with CatBoost.

## Repository structure

    README.md
    requirements.txt
    .gitignore
    notebooks/Week12_IANN_vs_CatBoost.ipynb   complete implementation

## Data

Wisconsin Diagnostic Breast Cancer: 569 patients, 30 features, 357 benign and 212 malignant.
Source: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

No download is needed: the notebook uses the copy shipped with scikit-learn. To use the UCI file instead, put `wdbc.data` in the folder the notebook runs from (`notebooks/`). With the scikit-learn copy, patient IDs are row numbers.

## Installation

Python 3.12.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Execution

Full run (allow 30 minutes or more, depending on the machine):

    cd notebooks
    jupyter nbconvert --to notebook --execute Week12_IANN_vs_CatBoost.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=-1

Or open it with `jupyter notebook` and choose **Run All**. In Google Colab, upload the notebook and choose **Run all**; missing libraries are installed, but Colab's versions may differ from `requirements.txt`.

Quick check that the code runs (3 splits; the numbers are not the reported ones). On Linux or macOS, prefix the full-run command with `QUICK=1`. On Windows PowerShell, first run `$env:QUICK=1`.

## Contents of the notebook

| Part | Content |
|---|---|
| Sections 1–8 | Data, preprocessing, IANN (30 runs, 10-fold CV), CatBoost, comparison with the paper |
| Sections 9–10 | Taguchi L9, Grid, Random and Optuna tuning |
| Section 11 | Noise, missing values, limited training data |
| Section 12 | Hybrid stacking, cost-sensitive threshold |
| Section 13 | SHAP, permutation importance, hard cases |
| Optional extension | Multi-fidelity Q-learning architecture search |
| Sections 14–17 | Summary, limitations, observations |

## Experimental protocol

- Stratified 70/15/15 split; seeds 42–71 (30 runs). Week 12 uses seeds 42–51.
- 10-fold cross-validation with fold seed 42.
- The scaler is fitted on training data only. Hyperparameters and thresholds are chosen on validation data.
- Paired Wilcoxon signed-rank test; splits overlap, so p-values are optimistic.

## Main results

| Model | 30-run accuracy % | 10-fold CV % | Missed cancers (30 runs) |
|---|---|---|---|
| IANN | 97.83 ± 1.95 | 97.89 ± 1.89 | 39 |
| CatBoost | 96.98 ± 1.57 | 96.84 ± 2.58 | 51 |

Paper IANN: 98.8 % (30 runs), 98.7 % (10-fold). Tuning, the hybrid and the RL search gave no significant accuracy gain over the default IANN.

## Outputs

Week 12 tables and figures are written to `notebooks/week12_outputs/` and `week12_outputs.zip`.

## Reproducibility

- Seeds are fixed. Timings depend on the machine, and results can change with library versions.
- Library versions of the original saved outputs were not recorded. `requirements.txt` lists the versions used to test this repository.
- The RL results table in the notebook comes from a reference run with those versions. The RL code cell has no saved output until you run it.

## Limitations

One dataset with no external validation, small test sets (86 patients), and unequal tuning budgets (24 trials for the IANN, 12 for CatBoost).
