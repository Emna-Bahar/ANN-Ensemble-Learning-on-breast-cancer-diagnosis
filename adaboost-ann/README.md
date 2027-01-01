# AdaBoost-ANN with Taguchi L9

Individual model for **Project 1: ANN & Advanced Classification** (ESPRIT, Advanced Machine Learning).

**Author:** Safa Bel Hadj Fradj

An AdaBoost ensemble whose weak learners are small neural networks, tuned with a Taguchi L9 design and compared with the group's ANN (IANN) on the Wisconsin Diagnostic Breast Cancer dataset. The ANN, AdaBoost.M1, the decision stump, the Taguchi procedure and the statistical corrections are written by hand in NumPy.

**Main result:** AdaBoost-ANN reaches 97.21% test accuracy, against 97.83% for the group's IANN. The difference is not statistically significant.

## Files

| File | Content |
|---|---|
| [`Week12_AdaBoostANN_Taguchi_v2.ipynb`](Week12_AdaBoostANN_Taguchi_v2.ipynb) | Full study, with all outputs saved |
| [`adaboost_ann_30_splits.py`](adaboost_ann_30_splits.py) | Short script that reproduces the first four rows of the results table |
| [`figures/`](figures) | Figures exported from the notebook |
| [`requirements.txt`](requirements.txt) | Library versions |

## How to run

**Google Colab:** open the notebook and choose *Runtime > Run all*. SHAP and LIME are installed automatically if they are missing.

**On your computer** (Python 3.12 or 3.13), from this folder:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python adaboost_ann_30_splits.py   # results table, 1 to 2 minutes
jupyter notebook                   # full notebook, about 1 hour
```

No data download or GPU is needed: the code uses the WDBC copy included in scikit-learn. Keep scikit-learn 1.6.1, because another version can slightly change the results.

## Method

1. **Weak learner:** an ANN with one hidden layer (30 inputs, *h* hidden neurons, 1 output), trained by backpropagation. The patient weights enter the loss directly.
2. **Boosting:** AdaBoost.M1 trains the ANNs one after another. Misclassified patients get a higher weight, and the final score is a weighted vote.
3. **Tuning:** Taguchi L9 tests 9 of the 81 possible configurations on 10 validation sets, followed by a confirmation run.
4. **Evaluation:** the group's 30 stratified splits (70/15/15, seeds 42 to 71), identical for every model.

| Factor | Levels tested | Selected |
|---|---|---:|
| Hidden neurons per ANN | 2, 5, 10 | 10 |
| Maximum number of ANNs | 10, 25, 50 | 25 |
| Shrinkage η | 0.1, 0.5, 1.0 | 0.1 |
| Epochs per ANN | 20, 50, 100 | 100 |

The optimum predicted by Taguchi (10, 50, 1.0, 100) was not confirmed: 95.93% validation accuracy, against 96.74% for the best tested configuration. The best tested configuration was therefore kept.

![Taguchi main effects](figures/taguchi_main_effects.png)

## Results

Mean over the 30 test sets. FN (missed cancers) and FP (false alarms) are totals over 2,580 test cases.

| Model | Accuracy | Sensitivity | Specificity | AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|
| IANN (group reference) | **97.83% ± 1.95** | 95.94% | **98.95%** | **99.57%** | 39 | **17** |
| AdaBoost-stumps (classical) | 96.36% ± 1.95 | 94.06% | 97.72% | 99.17% | 57 | 37 |
| AdaBoost-ANN (untuned) | 96.98% ± 1.72 | 95.10% | 98.09% | 99.40% | 47 | 31 |
| AdaBoost-ANN (Taguchi) | 97.21% ± 1.85 | **96.15%** | 97.84% | 98.59% | **37** | 35 |
| AdaBoost-ANN (nested Taguchi) | 96.98% ± 1.99 | 95.94% | 97.59% | 99.35% | 39 | 39 |

- No difference is significant (Nadeau-Bengio corrected t-test with Holm correction).
- **Nested Taguchi (96.98%) is the most reliable estimate**, because its tuning never uses patients from the test set being evaluated. It equals the untuned model, so Taguchi brought no measurable gain here.

![Accuracy on the 30 test sets](figures/model_comparison.png)

### Robustness

With 20% wrong training labels, AdaBoost-ANN loses 1.59 points, classical AdaBoost 7.10 and IANN 1.67. With strong noise on the test measurements (0.5 SD), AdaBoost-ANN loses 2.83 points and IANN 2.33.

![Robustness to noise and wrong labels](figures/robustness.png)

### Hard patients

AdaBoost gives a high weight to patients that are difficult to classify. The 19 patients that IANN misclassified at least once have a mean weight of 9.90, against 0.68 for the others. These weights can help to find unusual or mislabelled training cases.

![Hard patients](figures/hard_patients.png)

### Explainability

SHAP, LIME, permutation importance, partial dependence and occlusion are compared. The most important features for AdaBoost-ANN are `concave_points_worst`, `texture_worst` and `radius_worst` (SHAP). Higher worst radius, concavity and area push the score towards malignant in all 30 splits.

![SHAP values](figures/shap_beeswarm.png)

### Optional RL extension

A hand-written REINFORCE agent replaces Taguchi with the same budget of 10 configurations. It reaches 97.42% expected test accuracy, against 97.21% for Taguchi, which is not a significant difference (p = 0.67). Its mean reward does not increase over time, so learning was not demonstrated.

## Limitations

- One dataset of 569 patients, without external validation.
- The 30 splits overlap, so the corrected tests are an approximation.
- The patients used for the main Taguchi tuning also appear in test sets. The nested version corrects this.
- The AdaBoost-ANN output is a voting score, not a calibrated probability.
- This is a course project, not a medical tool.

## Main references

- Rahman et al. (2021). ANN with Taguchi method for robust classification of breast cancer. *PeerJ Computer Science* 7:e344. https://doi.org/10.7717/peerj-cs.344
- Freund & Schapire (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *JCSS* 55(1).
- Nadeau & Bengio (2003). Inference for the generalization error. *Machine Learning* 52(3).
- Lundberg & Lee (2017). A unified approach to interpreting model predictions. *NeurIPS 30*.
- Dataset: [UCI WDBC](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic)

The full list is at the end of the notebook.
