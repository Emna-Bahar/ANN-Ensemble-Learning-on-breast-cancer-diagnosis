# ANN vs Random Forest for Breast Cancer Diagnosis (WDBC)

Reproduction and extension of Rahman et al. (2021), *Artificial Neural Network with Taguchi Method for Robust Classification Model to Improve Classification Accuracy of Breast Cancer*, [PeerJ Computer Science 7:e344](https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/).

This notebook is the **Random Forest part** of a group project (Advanced Machine Learning, Project 1, ESPRIT, Group 1).
Author: **Emna Bahar**

## Objective

- Reproduce the paper's neural network (ANN) and compare it with a Random Forest (RF).
- Try improvements: data split, ANN architecture, RF tuning with Optuna, a hybrid ANN + RF.
- Study uncertainty, robustness, the cost of errors and explainability.
- Test whether a reinforcement learning (RL) agent can search architectures with less computation.

## Dataset

[Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): 569 patients, 30 numeric features, 357 benign and 212 malignant, no missing values.

The data is loaded with `sklearn.datasets.load_breast_cancer()`, so no download is needed. Malignant is coded as `1`.

## Experimental protocol

- Stratified 70 / 15 / 15 split (train / validation / test).
- 30 random splits (seeds 42 to 71), the same for all compared models.
- Architecture, RF settings and thresholds are chosen on validation. The test set is used to report.
- Standardisation is fitted on the training set only, inside a scikit-learn `Pipeline`.
- Paired Wilcoxon tests. The splits share patients, so p-values are optimistic.
- Exceptions: robustness uses 10 seeds, RL uses 20 seeds, XAI feature importance and SHAP use seed 42.

## Notebook structure

| Part | Content |
|---|---|
| 1 | Baseline: ANN with 15 hidden neurons vs default RF (300 trees) |
| 2 | Split ratios, 21 ANN architectures, activations, optimisers, weight decay, Optuna, hybrid model, computing cost |
| 3 | "Not sure" threshold, noise, missing values, less training data, decision threshold |
| 4 | XAI: permutation importance, SHAP, LIME, individual patients, error analysis |
| 5 | Multi-fidelity RL (Q-learning) compared with Random Search, Optuna and Successive Halving |
| 6 | Summary |

## Main results

Mean test results over 30 splits. Missed cancers and false alarms are totals over the 30 test sets (2,580 predictions).

| Model | Accuracy (%) | Missed cancers | False alarms |
|---|---|---|---|
| Hybrid ANN + RF (average of probabilities) | **97.98 ± 1.70** | 33 | 19 |
| ANN 1×15 (paper architecture) | 97.83 ± 1.95 | 39 | 17 |
| ANN 2×10 (selected on validation) | 97.52 ± 1.64 | 39 | 25 |
| RF, default | 96.40 ± 1.89 | 53 | 40 |
| RF, tuned with Optuna | 95.97 ± 2.02 | 54 | 50 |

The paper reports 98.8% accuracy for its ANN.

### Key findings

- **ANN vs RF:** the ANN is more accurate than the default RF (p = 0.0068).
- **Optuna:** no measurable gain for the RF (p = 0.12).
- **Hybrid:** better than the selected 2×10 ANN (p = 0.016, not corrected for multiple tests). It is only 0.15 point above the 1×15 ANN, and this gap was not tested.
- **"Not sure" option:** with a confidence threshold of 0.94, the ANN sends 16.2% of patients to a doctor. It is 99.35% accurate on the others, and 78% of its errors are flagged.
- **Robustness:** the ANN stays above the RF under noise, missing values and less training data.
- **XAI:** ANN and RF agree only partly (SHAP Spearman 0.68, 7 common features in the top 10).
- **RL:** no clear benefit. The agent reaches 97.97% test accuracy, the same as the paper network without any search. A quick evaluation poorly predicts the full one (Spearman 0.07).

## How to run

The saved run used Python 3.13.

```bash
pip install numpy pandas scipy scikit-learn matplotlib seaborn joblib optuna shap lime jupyter
jupyter notebook ANN_RF_Emna_Bahar.ipynb
```

Then run all cells in order. A full run takes more than 30 minutes with 2 CPU cores, depending on the machine.

To check quickly that everything runs (small budgets, results not comparable):

```bash
NB_FAST=1 jupyter notebook ANN_RF_Emna_Bahar.ipynb
```

Library versions are not pinned, so the Optuna and RF results may differ slightly between environments.

## Limitations

- One dataset only, with no external validation.
- Small validation and test sets (86 patients each).
- Dropout was not tested.
- This is a research project, not a medical device.
