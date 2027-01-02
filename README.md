# ANN vs Adaptive Stacking on WDBC — Optimization, Robustness, XAI and RL

**Advanced Machine Learning · Project 1 (ANN & Advanced Classification) · Group 1 · ESPRIT**  
**Author:** Bilel Saadani (Stacking track, 4CCE7)  
**Reference paper:** Rahman et al. (2021), [Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer](https://doi.org/10.7717/peerj-cs.344).  
**Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC), 569 samples, 30 numerical features, 357 benign and 212 malignant.

## 1. Objective and individual contribution

This branch contains my individual investigation of stacking, using a dedicated meta-classifier to combine the probability predictions of multiple base classifiers. The goal is to improve malignant-class F1 while comparing the adaptive model with a simple ANN, fixed stacking, soft voting and a tuned ANN.

My contribution covers:

- Joint optimization of the base-model subset, dedicated meta-classifier and hyperparameters with Optuna.
- Leakage-aware nested cross-validation and controlled comparisons.
- Robustness under simulated noise and missing measurements.
- Explainable AI (XAI) through permutation importance and global/local SHAP explanations.
- A reinforcement learning (RL) experiment using tabular Q-learning to select stacking architectures.

## 2. Files and quick start

| File | Purpose |
|---|---|
| `ANN_Stacking_bilel_saadani.ipynb` | Complete original final V2 notebook, including RL and the results export |
| `README.md` | Method, recorded results and limitations |
| `requirements.txt` | Recorded library versions and local notebook interface |

### Google Colab (recommended)

[Open the notebook in Colab](https://colab.research.google.com/github/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/blob/ANN_Stacking/ANN_Stacking_bilel_saadani.ipynb) once this branch is published, or upload the notebook directly to Colab. Select a CPU runtime and choose **Runtime → Run all**.

The dataset is loaded directly from scikit-learn. No separate dataset file is required. The notebook installs Optuna, XGBoost and SHAP. To match the recorded run more closely, use the versions in `requirements.txt`. If Colab asks for a runtime restart after installing dependencies, restart and rerun the cells. The default run includes hundreds of candidate evaluations and may take substantially longer than a simple single-model experiment.

### Local execution

Use a fresh Python 3.13 environment, preferably matching the recorded Python 3.13.18.

```bash
git clone https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis.git
cd ANN-Ensemble-Learning-on-breast-cancer-diagnosis
git switch ANN_Stacking
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell alternative: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
jupyter notebook ANN_Stacking_bilel_saadani.ipynb
```

The notebook's `%pip` cells work in Colab/Jupyter. With the dependencies already installed, they can be skipped. Versions and timing may differ with the environment.

## 3. Data preparation and evaluation

- Label encoding: malignant = 1, benign = 0.
- All 30 original features are retained. No oversampling or feature deletion is applied.
- Initial stratified split with seed 42: training (397 samples), validation (86), benchmark test (86).
- The 483 training and validation samples form the development set.
- Main experiment: 10 stratified outer folds, with 3 inner folds for the search within each training partition.
- StandardScaler is fitted inside training pipelines to prevent leakage. Base-model probabilities used for meta-classifier training are generated out of fold.
- The main outer-fold decision threshold is 0.50. Metrics include accuracy, malignant precision, recall, F1, specificity, ROC-AUC, average precision and balanced accuracy.
- The original V2 search uses scikit-learn's F1 scorer on estimator predictions. Outer metrics use the predicted malignant probability at 0.50. Calibrated SVM predictions can differ under these two conventions.

The benchmark was examined in earlier experiments. It is exploratory evidence and must not be treated as an unseen external validation set.

## 4. Model architecture and optimization

The stacking procedure uses logistic regression (LR), support vector machines (SVM), Extra Trees (ET) and XGBoost (XGB). Optuna chooses among three candidate subsets and three meta-classifiers.

| Candidate base subset | Base classifiers |
|---|---|
| original | LR + SVM + ET |
| boost | LR + SVM + XGB |
| all | LR + SVM + ET + XGB |

Meta-classifiers: logistic regression, RBF SVM or XGBoost. The meta-classifier receives base probabilities only (`passthrough=False`). The Optuna TPE search evaluates 30 candidates per outer fold and covers all nine subset/meta-classifier combinations before further search.

The final Optuna architecture selected on the full development set was **LR + SVM + XGBoost with an SVM meta-classifier**. The fixed comparator uses LR, SVM and Extra Trees with an LR meta-classifier. The reference ANN is an approximate 15-neuron implementation.

## 5. Results on the identical 10 outer folds

These values come from the saved output of the final notebook run. Scores are mean fold percentages.

| Model | Accuracy | F1 | Recall |
|---|---:|---:|---:|
| **Fixed stacking** | **97.51%** | **96.63%** | **96.11%** |
| Q-learning stacking | 97.10% | 96.11% | 95.56% |
| Adaptive stacking V2 (Optuna) | 97.10% | 96.06% | 95.00% |
| Tuned ANN | 96.90% | 95.81% | 95.00% |
| IANN baseline | 96.90% | 95.76% | 94.44% |
| V2 bases with fixed LR meta | 96.89% | 95.76% | 94.44% |
| V2 base soft vote | 96.89% | 95.73% | 93.89% |

### Detailed comparison

| Metric | IANN baseline | Adaptive stacking V2 |
|---|---:|---:|
| Accuracy | 96.90% | 97.10% |
| F1 | 95.76% | 96.06% |
| Precision | 97.22% | 97.30% |
| Recall | 94.44% | 95.00% |
| Specificity | 98.37% | 98.37% |
| ROC-AUC | 99.25% | 99.21% |
| Average precision | 99.08% | 98.70% |
| Balanced accuracy | 96.41% | 96.68% |

Adaptive stacking gained 0.30 F1 percentage points over the approximate ANN. The fixed stack performed best in this experiment. These descriptive differences do not establish statistical superiority.

The threshold experiment selected a secondary threshold using inner out-of-fold predictions. Mean F1 went from 96.06% at 0.50 to 95.80% with the selected thresholds, with unchanged mean recall (95.00%). The primary comparison therefore retains 0.50.

## 6. Robustness and explainability

### Robustness

The same synthetic perturbations were applied to outer-validation samples for both models.

| Scenario | ANN F1 | Adaptive stacking F1 |
|---|---:|---:|
| Clean | 95.76% | 96.06% |
| Gaussian noise (0.4 training SD) | 95.06% | 94.00% |
| 20% missing measurements, training median imputation | 94.78% | 93.82% |

The ANN was more robust under these severe perturbations. The fixed and Q-learning stacks were not included in this robustness study.

### XAI

Permutation importance measures the change in F1 when a feature is shuffled. Model-agnostic permutation SHAP estimates feature contributions to the probability of malignancy for both models. Global rankings and local explanations of correct and incorrect predictions are included.

- Leading ANN SHAP features: worst texture, worst concavity, worst symmetry.
- Leading adaptive stacking SHAP features: worst texture, worst perimeter, worst area.
- Spearman correlation between permutation rankings: 0.708.
- Mean top-five permutation-feature Jaccard agreement across fold pairs: 0.141 for ANN and 0.205 for adaptive stacking.

Feature attributions depend on the model, feature correlations and the SHAP background. They cannot establish medical causes.

## 7. Reinforcement learning extension

The RL agent makes two decisions: select a base-model subset and then select its meta-classifier. A new Q-table is initialized for each outer training partition.

| Element | Configuration |
|---|---|
| Agent | Tabular Q-learning |
| Reward | Mean malignant F1 over 3 inner folds |
| Budget | 30 candidates per outer fold |
| Learning rate | 0.40 |
| Discount | 1.0 |
| Exploration | Try all nine pairs first, then epsilon decreases from 0.90 to 0.15 |

| Search strategy | Mean outer F1 | Mean search time per fold |
|---|---:|---:|
| Optuna TPE | 96.06% | 93.71 s |
| Q-learning | 96.11% | 98.21 s |

The RL strategy gained only 0.046 F1 percentage points. Across the ten folds it won two, tied seven and lost one. It sampled other hyperparameters randomly, while Optuna used TPE. The matched candidate budget compares two complete search strategies and does not isolate the effect of Q-learning. The final RL architecture selected on development data was LR + SVM + XGBoost, with XGBoost as the meta-classifier.

## 8. Relationship to the group comparison

The group's final report and main README separately report **98.02%** mean accuracy for the untuned ANN + SVM + Random Forest group stack on 30 shared splits (31 missed cancers, 20 false alarms, paired Wilcoxon p = 0.24 versus the reference ANN). The group ANN achieved 97.83%. The group stack is a separate architecture evaluated using a different protocol and was recomputed with a separate script according to the main README.

The numbers in Section 5 describe the individual notebook's 10-fold nested experiment, not the 30-split group comparison. The optional `RUN_30` block in the notebook was disabled in the recorded run. It uses seeds 0–29 by default, so the exact group splits (42–71) and settings would need to be aligned before making a direct group comparison.

## 9. Reproducibility and limitations

The final notebook generates `Bilel_Saadani_Stacking_RL_Results.zip` containing CSV metrics, outer-fold predictions, search trials, Q-tables, figures, fitted models, the run configuration, data split manifest and an English report draft. The README reflects the previously saved run. The notebook is supplied with empty output cells and regenerates its results when executed.

The WDBC dataset is small, outer training folds overlap, and the benchmark has already been observed. Synthetic corruption is an approximation. The individual ANN is not a verified reproduction of the paper's Taguchi procedure. The small search budget and single dataset limit conclusions about the best architecture. Independent external validation and a consistent group-wide protocol are required for stronger conclusions.

This is an academic research project and is not intended for clinical diagnosis.

## 10. References

- Rahman et al. (2021). [Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer](https://doi.org/10.7717/peerj-cs.344).
- [UCI Wisconsin Diagnostic Breast Cancer dataset](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- Lundberg and Lee (2017). *A Unified Approach to Interpreting Model Predictions*.
- [Optuna documentation](https://optuna.readthedocs.io/).
- [scikit-learn documentation](https://scikit-learn.org/).
