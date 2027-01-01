# ANN vs Ensemble Learning on Breast Cancer Diagnosis

**Group 1 · Project 1 · Advanced Machine Learning · ESPRIT**

We reproduce the neural network (ANN) of [Rahman et al. (2021)](https://doi.org/10.7717/peerj-cs.344) on the WDBC breast cancer dataset and compare it with six ensemble approaches. We also study tuning, robustness, explainability (XAI) and reinforcement learning (RL).

**Main result:** our ANN reaches **97.83%** test accuracy (98.8% in the paper). The best combination, a stack of ANN, SVM and Random Forest, reaches 98.02%, but no ensemble is proven better than the ANN.

## What is on `main`

| File | Content |
|---|---|
| [`Group_ANN_IANN.ipynb`](Group_ANN_IANN.ipynb) | Group notebook: data exploration, reproduction of the paper's ANN (called IANN), 30 runs, 10-fold cross-validation, comparison with the paper |
| [`Group1_Scientific_Report.pdf`](Group1_Scientific_Report.pdf) | Full report: method, results of all the models, limitations, references |

## Team and branches

Each member studied one approach. The code is in a separate branch.

| Approach | Member | Original idea | Code |
|---|---|---|---|
| Gradient Boosting | Oumaima Ben Hammou | Ten extra inputs: worst value ÷ mean value | [`ANN_GB`](https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/tree/ANN_GB) |
| Random Forest + ANN | Emna Bahar | A "not sure" answer that sends the case to a doctor | [`ANN_Random-Forest`](https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/tree/ANN_Random-Forest) |
| AdaBoost with ANNs | Safa Bel Hadj Fradj | Boosting weights used to find hard patients | [`ANN_AdaBoost`](https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/tree/ANN_AdaBoost) |
| CatBoost + ANN | Maryem Rabhi | Two models joined to resist noisy data | [`ANN_CatBoost`](https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/tree/ANN_CatBoost) |
| CS-ANN (cost-sensitive group of ANNs) | Azer Aissaoui | A missed cancer counts as five false alarms | [`cs-Ann`](https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/tree/cs-Ann) |
| Stacking | Bilel Saadani | The search chooses which models to combine | Report, Section 7.5 |

## Dataset

[Wisconsin Diagnostic Breast Cancer (WDBC)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic): 569 patients, 30 measurements of cell nuclei, 357 benign and 212 malignant cases.

No download is needed. The notebooks use the copy included in scikit-learn.

## How to run

**Google Colab:** [open the group notebook](https://colab.research.google.com/github/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis/blob/main/Group_ANN_IANN.ipynb), then choose *Runtime > Run all*.

**On your computer** (Python 3.13):

```bash
git clone https://github.com/Emna-Bahar/ANN-Ensemble-Learning-on-breast-cancer-diagnosis.git
cd ANN-Ensemble-Learning-on-breast-cancer-diagnosis
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install "scikit-learn==1.6.1" "numpy==2.4.6" "pandas==2.2.3" matplotlib seaborn jupyter
jupyter notebook Group_ANN_IANN.ipynb
```

The group notebook runs in about one minute, without a GPU. Another version of scikit-learn can change the results slightly.

**To run a member's part**, switch to the branch:

```bash
git switch ANN_GB
```

Use a new virtual environment for each branch, because the library versions are not the same.

## Experimental protocol

- **Split:** stratified, 70% training, 15% validation, 15% test (397 / 86 / 86 patients)
- **Repetition:** 30 splits (seeds 42 to 71), identical for every model in the results table
- **No leakage:** scaling and tuning never use the test patients
- **Reference ANN:** 30 inputs, 15 sigmoid neurons, 1 output, Adam optimizer, learning rate 0.0005
- **Statistics:** paired Wilcoxon test, Holm correction, and the Nadeau-Bengio corrected t-test

Some studies (robustness, RL, tuning of the ANN) use fewer splits. Section 6.5 of the report gives the details.

## Results

Mean test accuracy over the 30 splits. Missed cancers and false alarms are totals over the 30 test sets (2,580 predictions).

| Model | Accuracy (%) | AUC (%) | Missed cancers | False alarms | p vs ANN |
|---|---:|---:|---:|---:|---:|
| ANN + SVM + RF (stacking) † | 98.02 ± 1.53 | 99.55 | 31 | 20 | 0.24 |
| ANN + Random Forest (average) | 97.98 ± 1.70 | 99.46 | 33 | 19 | 0.42 |
| **ANN, 15 neurons (reference)** | **97.83 ± 1.95** | **99.57** | **39** | **17** | – |
| Gradient Boosting, tuned + ratios | 97.83 ± 1.67 | 99.48 | 36 | 20 | 0.72 |
| ANN + Gradient Boosting (stacking) | 97.71 ± 1.69 | 99.52 | 38 | 21 | 0.60 |
| ANN + CatBoost (stacking) † | 97.64 ± 1.66 | 99.53 | 39 | 22 | 0.48 |
| AdaBoost-ANN (Taguchi) | 97.21 ± 1.85 | 98.59 | 37 | 35 | 0.027 |
| CatBoost | 96.98 ± 1.57 | 99.32 | 51 | 27 | 0.044 |
| Random Forest, default | 96.40 ± 1.89 | 99.17 | 53 | 40 | 0.007 |
| Gradient Boosting, default | 96.05 ± 2.08 | 99.08 | 56 | 46 | 0.0002 |
| Random Forest, tuned (Optuna) | 95.97 ± 2.02 | 99.09 | 54 | 50 | 0.0008 |

The p-values come from the Wilcoxon test, without correction. After the Holm correction, only the default Gradient Boosting and the tuned Random Forest stay below the ANN. With the stricter corrected t-test, no difference is significant.

† Recomputed on the 30 common splits with an extra script that is not in this repository.

## Key findings

1. **Reproduction:** we are 0.97 point below the paper, which is less than one test patient. The corrected 95% interval (95.8 to 99.8%) contains the published 98.8%.
2. **Tuning:** it clearly helps only Gradient Boosting (+0.69 point, p = 0.002). The ratio features add another 1.09 points.
3. **Combining models:** the gains are small (+0.19 point at best) and not proven.
4. **Robustness:** with noisy data, the ANN loses less accuracy than the compared model in 5 tests out of 6.
5. **XAI:** the models agree on the main themes (size, concavity, texture), but not on the exact order.
6. **Errors:** all 56 errors of the ANN come from only 19 patients, which explains why accuracy stops near 98%.
7. **Decision threshold:** lowering it reduces missed cancers but adds false alarms.
8. **RL:** six prototypes show no proven benefit over the usual tuning methods.

## Limitations

- One public dataset, with no test on patients from another hospital.
- Small test sets: one error changes the accuracy by 1.16 points.
- The 30 splits share patients, so ordinary p-values are too optimistic.
- The tuning effort is not the same for every model.

**This is a student research project. It is not a medical device and must not be used for diagnosis.**

## References

- Rahman, M. A., Muniyandi, R. C., Albashish, D., Rahman, M. M., & Usman, O. L. (2021). Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer. *PeerJ Computer Science*, 7, e344. https://doi.org/10.7717/peerj-cs.344
- Wolberg, W. H., Street, W. N., & Mangasarian, O. L. Breast Cancer Wisconsin (Diagnostic). *UCI Machine Learning Repository*. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

The full list of references is in the report.
