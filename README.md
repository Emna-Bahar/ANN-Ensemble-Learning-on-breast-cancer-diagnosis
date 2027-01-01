# ANN vs Gradient Boosting on WDBC — Optimization, Robustness, XAI and RL

**Advanced Machine Learning · Project 1 (ANN & Advanced Classification) · Group 1 · ESPRIT**
**Author:** Oumaima Ben Hammou (Gradient Boosting track)
**Reference paper:** Rahman et al. (2021), *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer*, PeerJ Computer Science 7:e344.
**Dataset:** Wisconsin Diagnostic Breast Cancer (WDBC) — 569 patients, 30 numeric features, 357 benign / 212 malignant.

This branch contains **my part of the group project**: a study of **Gradient Boosting (GB)** compared with the paper's **15-neuron ANN (IANN)**, with hyper-parameter optimization (Optuna), ANN+GB combinations, a clinical "second opinion" system, robustness tests, explainability (XAI), and an optional Reinforcement Learning (RL) extension. Every other member works on her own algorithm in her own branch; all branches use the same protocol (see [Team compatibility](#11-compatibility-with-the-team-protocol)) so that results can be merged into one comparison.

---

## 1. Research questions and hypotheses

The reference paper reports 98.8 % accuracy for an ANN whose hidden layer size was chosen with the Taguchi method. Our reproduction (Week 11) gives about 97.8 % for the same network, and the untuned GB is clearly behind (≈ 96.0 %). This branch asks how far the GB can be pushed, and whether the answer is robust.

| ID | Hypothesis | Verdict (this work) |
|---|---|---|
| H1 | Hyper-parameter optimization improves the GB compared with its default settings | **Supported** (+0.69 pt, p = 0.0021), but about 85 times slower than the default GB |
| H2 | The optimized GB catches up with the ANN | **Supported only with the added ratio features** (97.83 % vs 97.83 %, p = 0.72); the plain tuned GB stays about 1.1 pt lower |
| H3 | Combining ANN and GB beats the ANN alone | **Not supported** (weighted vote 97.40 %, stacking 97.71 %, both p > 0.05) |
| H4 | The ANN is more robust to noise and missing data | **Supported** for noise and missing values (see the caveat in [Limitations](#9-limitations-and-caveats)); mixed for small training sets |
| H5 | An RL agent tunes the GB better than random search at equal budget | **Not supported** (better on 8/15 seeds, p = 0.56) |

---

## 2. Quick start

**Google Colab (recommended).** Upload `ANN_GB_oumaima_ben_hammou.ipynb`, then `Runtime > Run all`.

**Local.**

```bash
git clone <repository-url>
git checkout <this-branch>
pip install -r requirements.txt
jupyter notebook ANN_GB_oumaima_ben_hammou.ipynb
```

Notes:

* The first code cell runs `! pip install -q optuna shap` (a notebook shell command: it works in Colab and Jupyter, not in a plain Python script).
* The dataset is loaded with `sklearn.datasets.load_breast_cancer`, which is the same WDBC data as the UCI file (no internet needed, no file to download).
* **Runtime:** the main experiment loop (30 seeds × Optuna) took about **75 minutes** on Colab; the other sections add a few minutes. Parallelism uses all CPU cores (`N_JOBS = os.cpu_count()`).
* If Optuna is not installed, the notebook falls back to a **simplified TPE** written for the project (same API). The printed line `Optimizer used:` says which one ran. Results with the fallback are not identical to Optuna's.

---

## 3. Contents of this branch

| File | Description |
|---|---|
| `ANN_GB_oumaima_ben_hammou.ipynb` | Complete, commented notebook (data, baseline, optimization, combinations, second opinion, robustness, XAI, calibration, RL, summary) |
| `README.md` | This document |
| `requirements.txt` | Python dependencies |

### Structure of the notebook

| Part | Content |
|---|---|
| 0 | Data loading, helper functions, optimizer (Optuna or fallback) |
| 1 | Paper-style baseline: ANN (15 neurons) vs default GB |
| 2.1–2.2 | Choice of the train/validation/test ratio and of the number of hidden neurons (10 → 20) |
| 2.3 | Optuna optimization: GB, GB + ratio features, HistGB, ANN; weighted vote; stacking |
| 2.4 | Multi-objective view: Pareto front (log-loss vs training time) |
| 3.1 | **Contribution**: GB as a *second opinion* on uncertain ANN predictions |
| 3.2 | Robustness: noise, missing values, small training sets |
| 3.3 | XAI: permutation importance, explanation of one error, SHAP |
| 3.4 | Clinical metrics, decision threshold, calibration (Brier, ECE) |
| 4 | **Optional RL**: Q-learning agent that tunes the GB |
| 5 | Summary sentences computed by the code, limitations |

---

## 4. Experimental protocol

* **Data:** 569 patients; label `1 = malignant`, `0 = benign`; no missing values.
* **Splits:** stratified **70 % train / 15 % validation / 15 % test** (398 / 85 / 86 patients), repeated for **30 seeds (42 to 71)**. The same 30 splits are used for every model, so all comparisons are **paired**.
* **Role of each part (no leakage):**
  * *train* — fit the models and tune the hyper-parameters (5-fold cross-validation on the training part only, metric = log-loss);
  * *validation* — choose between variants, choose the vote weight and the second-opinion threshold τ;
  * *test* — used **once**, for the final scores.
* **Metrics:** accuracy, precision, recall (sensitivity), F1, ROC-AUC, PR-AUC, **FN** (missed cancers), **FP** (false alarms), training time (tuning time included).
* **Statistics:** paired **Wilcoxon** signed-rank tests over the 30 seeds.
* **Robustness and XAI** use the first 10 seeds; **RL** uses the first 15 seeds.

---

## 5. Models and hyper-parameter search

### Gradient Boosting in one paragraph

Gradient Boosting builds a model by adding **small decision trees one after another**. Each new tree learns to correct the errors of the previous ones (it fits the gradient of the log-loss), and its contribution is scaled by the learning rate. The sum of all trees is turned into a probability of malignancy. Very shallow trees (depth 1, "stumps") give an almost additive model.

### Compared models

| Model | Description |
|---|---|
| ANN (15) | Paper IANN: 30 → 15 (logistic) → output, Adam, `alpha = 1e-4`, `lr = 5e-4`, StandardScaler |
| ANN tuned | Optuna over layers (1–2), neurons (10–20), activation, learning rate, L2 (15 trials per seed) |
| GB default | scikit-learn default GB |
| GB tuned | Optuna over 6 hyper-parameters (25 trials per seed); the default configuration is tried first |
| GB tuned + ratios | Same, with 10 extra features `worst / mean` |
| HistGB tuned | Histogram-based GB tuned with Optuna |
| Weighted vote ANN+GB | `w·p_ANN + (1−w)·p_GB`, with `w` chosen on validation by minimizing the log-loss (grid of 101 values) |
| Stacking ANN+GB | Logistic-regression meta-model, 5-fold inner CV |

### GB search space (Optuna, TPE sampler)

| Hyper-parameter | Range |
|---|---|
| `n_estimators` | 50 to 400 (step 50) |
| `learning_rate` | 0.01 to 0.3 (log scale) |
| `max_depth` | 1 to 4 |
| `subsample` | 0.5 to 1.0 |
| `min_samples_leaf` | 1 to 10 |
| `max_features` | `None`, `sqrt`, `log2` |

---

## 6. Results

All values are **test-set** results averaged over 30 seeds unless stated otherwise.

### 6.1 Baseline and design choices

| Model | Accuracy % | Recall % | Missed cancers (FN, 30 runs) |
|---|---|---|---|
| ANN (15 neurons) | 97.83 ± 1.95 | 95.94 | 39 |
| GB default | 96.05 ± 2.08 | 94.17 | 56 |

Paired Wilcoxon p = 0.0002. The paper reports 98.8 %; our reproduction of the same network is about one point lower.

* **Number of hidden neurons (validation accuracy, 10 to 20 neurons):** the whole range stays between 97.40 % and 97.67 % (gap **0.27 pt**), so the paper's 15 neurons is already on a plateau.
* **Split ratio (validation accuracy of the default GB):** 50/25/25 → 95.23 %, 60/20/20 → 95.29 %, 70/15/15 → 95.27 %, 80/10/10 → 96.55 %. The 80/10/10 split wins on validation, but we **keep 70/15/15** to stay comparable with the paper and with the group, and because it gives more test patients (86 instead of 57). Validation accuracies of different splits are not strictly comparable (their validation sets have different sizes).

### 6.2 Main comparison

| Model | Val acc % | **Test acc %** | Std (pts) | Recall % | F1 % | ROC-AUC % | FN | FP | Time (s) |
|---|---|---|---|---|---|---|---|---|---|
| ANN (15) | 97.64 | **97.83** | 1.95 | 95.94 | 97.03 | 99.57 | 39 | 17 | 1.0 |
| ANN tuned | 97.17 | 97.67 | 2.00 | 96.15 | 96.84 | 99.38 | 37 | 23 | 49.6 |
| GB default | 95.27 | 96.05 | 2.08 | 94.17 | 94.68 | 99.08 | 56 | 46 | 1.1 |
| GB tuned | 96.40 | 96.74 | 1.87 | 95.31 | 95.61 | 99.28 | 45 | 39 | 93.6 |
| **GB tuned + ratios** | 97.52 | **97.83** | **1.67** | **96.25** | 97.06 | 99.48 | **36** | 20 | 95.5 |
| HistGB tuned | 96.24 | 96.16 | 1.98 | 94.27 | 94.83 | 99.14 | 55 | 44 | 46.8 |
| Weighted vote ANN+GB | 97.21 | 97.40 | 1.77 | 95.42 | 96.46 | 99.45 | 44 | 23 | 94.6 |
| Stacking ANN+GB | 97.25 | 97.71 | 1.69 | 96.04 | 96.89 | 99.52 | 38 | 21 | 9.9 |

The boosting variant used in the later sections (second opinion, robustness, calibration) is the one with the best **validation** accuracy: **GB tuned + ratios**. Times include the tuning time.

### 6.3 Paired tests (test accuracy, 30 seeds)

| Comparison (A vs B) | A wins / ties / B wins | Wilcoxon p |
|---|---|---|
| GB tuned vs GB default | 15 / 12 / 3 | 0.0021 |
| GB tuned + ratios vs GB tuned | 14 / 12 / 4 | 0.0042 |
| ANN tuned vs ANN (15) | 8 / 12 / 10 | 0.4196 |
| ANN (15) vs GB tuned + ratios | 10 / 12 / 8 | 0.7221 |
| Weighted vote vs ANN (15) | 7 / 13 / 10 | 0.2361 |
| Stacking vs ANN (15) | 7 / 13 / 10 | 0.6040 |

### 6.4 Hyper-parameters chosen by Optuna (median over 30 seeds)

| Hyper-parameter | GB tuned | GB tuned + ratios |
|---|---|---|
| `n_estimators` | 250 (50–400) | 250 (50–400) |
| `learning_rate` | 0.101 | 0.089 |
| `max_depth` | **1** (1–4) | **1** (1–4) |
| `subsample` | 0.69 | 0.65 |
| `min_samples_leaf` | 7 | 7 |
| `max_features` | `sqrt` 15, `log2` 12, `None` 3 | `log2` 16, `sqrt` 12, `None` 2 |

The optimizer consistently chooses **many shallow trees (depth 1)**, i.e. an almost additive model, which fits the fact that WDBC is nearly linearly separable. For the tuned ANN, `tanh` (16 seeds) and `relu` (10) are preferred to the paper's logistic activation (4), and 1 or 2 hidden layers of 10–20 neurons are all chosen.

### 6.5 Performance versus cost (Pareto front, seed 42)

| CV log-loss | CV time (s) | Trees | Depth |
|---|---|---|---|
| 0.3475 | 0.43 | 50 | 1 |
| 0.1907 | 0.90 | 50 | 4 |
| 0.1253 | 1.72 | 200 | 1 |
| 0.1221 | 1.75 | 100 | 1 |
| 0.1218 | 4.22 | 250 | 1 |
| 0.1204 | 4.56 | 250 | 1 |

Going from 50 to about 100–250 shallow trees cuts the log-loss strongly; beyond that the gain is tiny. Small, shallow GBs are the best trade-off between error and cost.

### 6.6 Contribution: GB as a second opinion

**Workflow.** The ANN predicts. If its confidence `max(p, 1−p) ≥ τ`, the answer is accepted. Otherwise the tuned GB double-checks: if both agree the answer is accepted, if they disagree the case is **sent to the doctor**. τ is chosen on the validation set of each seed (at most 10 % of cases referred).

| Rule | Median τ | Cases referred | Accuracy on the rest | ANN errors flagged | Missed cancers flagged |
|---|---|---|---|---|---|
| Threshold only | 0.62 | 3.45 % | 98.61 % | 21 / 56 | 13 / 39 |
| **Second opinion** | 0.62 | **1.01 %** | 98.43 % | 16 / 56 | 8 / 39 |

The second opinion cuts the doctor's workload by about **70 %** and each referral is about **2.6 times more likely to be a real error**, but fewer ANN errors are flagged in total. It is a trade-off, not a free gain. "Flagged" means *sent for review*, not automatically corrected.

### 6.7 Robustness (10 seeds, mean test accuracy %)

| Perturbation | Level | ANN | GB (tuned + ratios) |
|---|---|---|---|
| Gaussian noise (× feature std) | 0 | 97.91 | 97.91 |
| | 0.25 | 97.21 | 96.05 |
| | 0.5 | 96.40 | 90.58 |
| | 1.0 | **91.98** | **79.42** |
| Missing values (median-imputed) | 10 % | 96.63 | 96.86 |
| | 20 % | 96.40 | 94.65 |
| | 30 % | **95.93** | **91.51** |
| Training-set size | 10 % | 95.23 | 94.65 |
| | 20 % | 95.35 | 95.81 |
| | 50 % | 98.14 | 97.09 |
| | 100 % | 97.91 | 97.91 |

### 6.8 Explainability (XAI)

* **Permutation importance** (10 seeds, log-loss increase when a feature is shuffled):
  * ANN top-5: `worst_texture`, `mean_texture`, `mean_fractal_dimension`, `worst_area`, `worst_radius`
  * GB top-5: `worst_texture`, `mean_texture`, `worst_concave_points`, `worst_area`, `mean_concave_points`
  * **3 of 5 features are shared** (`worst_texture`, `mean_texture`, `worst_area`): both models rely on cell texture and size, which is medically meaningful.
* **One explained error** (seed 42, truly malignant patient, GB probability of malignancy = 0.22). Each feature is replaced by its training median; *effect = P(patient) − P(patient with that feature at the median)*, so a **positive** effect means the patient's value pushes the prediction **towards malignant**.

  | Feature | Patient value | Effect |
  |---|---|---|
  | `mean_texture` | 23.29 | +0.12 |
  | `mean_concave_points` | 0.053 | +0.12 |
  | `worst_area` | 758.2 | +0.09 |
  | `mean_smoothness` | 0.087 | −0.06 |
  | `worst_concave_points` | 0.136 | +0.05 |

  The strongest features pointed the right way; the other features kept the total below 0.5, so the model saw a mixed profile.
* **SHAP** summary plots: `TreeExplainer` (exact) for the GB, `KernelExplainer` (approximation on 40 test patients) for the ANN. They require the `shap` package.

### 6.9 Clinical metrics, calibration and decision threshold

| Model | Brier score | ECE |
|---|---|---|
| ANN (15) | 0.0202 | 0.0324 |
| GB tuned + ratios | **0.0181** | **0.0089** |
| Weighted vote | 0.0214 | 0.0154 |

The GB's probabilities are better calibrated than the ANN's (lower is better).

Effect of the decision threshold (30 seeds pooled):

| Model | Threshold | Accuracy % | Recall % | Missed cancers | False alarms |
|---|---|---|---|---|---|
| ANN (15) | 0.5 | 97.83 | 95.94 | 39 | 17 |
| ANN (15) | 0.3 | 96.90 | 97.29 | 26 | 54 |
| GB tuned + ratios | 0.5 | 97.83 | 96.25 | 36 | 20 |
| GB tuned + ratios | 0.3 | 97.17 | 97.40 | 25 | 48 |

Lowering the threshold trades missed cancers for false alarms; the right value is a **clinical** choice, not a purely statistical one.

### 6.10 Optional RL extension: Q-learning that tunes the GB

**Formulation (Markov decision process).**

| Element | Definition |
|---|---|
| State | Last action taken and whether it improved the best score so far (or `start`) |
| Actions | 12 actions = one grid step up or down on one of the **same 6 hyper-parameters as Optuna**; moves leading to an already tested configuration are masked |
| Reward | Relative gain in CV log-loss compared with the best score so far, clipped to [−1, +1] |
| Episode | 25 model evaluations = default configuration + 7 random ones (exploration) + 17 guided by the agent |
| Agent | Tabular Q-learning, ε-greedy (ε = 0.2, α = 0.3, γ = 0.6); after 6 failures in a row it jumps to a neighbour of the best configuration found |
| Pre-training | The Q-table is first trained on 5 other splits (seeds 200–204) never used for evaluation; each evaluation seed starts from a copy of this table |

**Comparison at equal budget (25 evaluations, 15 seeds):**

| Method | CV log-loss (lower = better) | Test accuracy % |
|---|---|---|
| RL agent (Q-learning) | 0.0967 | 97.13 |
| Random Search (same grid) | 0.0983 | 97.21 |
| Optuna (TPE) | 0.0960 | 96.90 |

The RL agent beats random search on **8 of 15 seeds** (Wilcoxon p = 0.56): the difference is **not significant**, so **H5 is not supported**. The agent is competitive with Optuna on the CV metric, but test accuracies differ by less than one patient out of 86. A first version of the agent, which searched only 5 hyper-parameters, was worse than random search (CV log-loss 0.1160 vs 0.1076); part of the later improvement comes simply from the larger search space (random search itself improved when `max_features` was added). The agent is a hybrid (random exploration, then guided search), and exact values change slightly between runs.

---

## 7. Key takeaways

1. **Tuning helps the GB, but modestly** (96.05 % → 96.74 %) and at a high cost in time. Feature engineering (the 10 `worst / mean` ratios) adds another point and brings the GB to the ANN's level.
2. **The ANN is not beaten**: no GB variant, vote or stack is significantly better than the 15-neuron ANN, and optimizing the ANN's architecture does not help either.
3. **The paper's 98.8 % is not reproduced** in our protocol (≈ 97.8 %); differences of 1 to 2 points are in the range of the split-to-split variation (standard deviation ≈ 2 points on 86 test patients).
4. **The GB has the best calibrated probabilities and the fewest missed cancers** (36 vs 39), and is a useful **second opinion**: it cuts the number of referred cases by about 70 % compared with a threshold-only rule.
5. **The ANN is more robust** to strong noise and missing values.
6. **Both models rely on texture and size measurements**, consistent with medical intuition.
7. **RL does not beat conventional search** here; it is a working prototype, not a gain.

---

## 8. Reproducibility

* All 30 splits and the Optuna sampler are seeded (`SEEDS = 42..71`); the protocol is fixed in the first code cell.
* Results in this README were produced on Google Colab with Python 3.13, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, Optuna 5.1.0 and SHAP 0.54.1. Other library versions may change values in the second decimal.
* The RL part is stochastic: its exact numbers change slightly from one run to another.
* Quick smoke test: reduce `SEEDS`, `N_TRIALS` and `RL_SEEDS` in the first code cell (results are then **not** usable for the report).

---

## 9. Limitations and caveats

* **One dataset** (569 patients, a single source): no external validation, no clinical conclusion.
* **The 30 random splits overlap**, so p-values are optimistic; no correction for multiple comparisons.
* **Small test sets** (86 patients): one patient changes the accuracy by 1.2 points. The validation set (85 patients) is also small for choosing τ and the vote weight.
* **Optimization budget is small** (25 Optuna trials per seed; 15 for the ANN).
* **Robustness caveat:** the GB used in the noise experiments includes the `worst / mean` ratio features. Adding noise to `mean` can make these ratios unstable, so part of the GB's fragility may come from the ratios and not from boosting itself. A control with the tuned GB **without** ratios should be added before drawing a strong conclusion. The noise is simulated, not real measurement error.
* **XAI consistency:** permutation importance and the explained error use the *GB tuned* model (without ratios), whereas the second opinion, robustness and calibration use *GB tuned + ratios*.
* **Weighted vote:** an earlier version of the notebook chose the vote weight that *maximized* the validation log-loss; this was fixed (the weight now *minimizes* it, median ANN weight 0.35) and all vote results above use the corrected version.
* **RL:** simple tabular Q-learning, small budget; its seeds share patients, so learning from one seed to the next is not fully independent.
* **Simulated clinical workflow:** the second-opinion results count how many ANN errors end up in the referred group; they do not assume the doctor is always right.

---

## 10. References

1. Rahman, M. M., et al. (2021). *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer.* PeerJ Computer Science, 7:e344. https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
2. Wolberg, W. H., Street, W. N., Mangasarian, O. L. *Breast Cancer Wisconsin (Diagnostic)* dataset, UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
3. Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5).
4. Akiba, T., et al. (2019). Optuna: a next-generation hyperparameter optimization framework. *KDD 2019*.
5. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS 2017* (SHAP).
6. Pedregosa, F., et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12.

---

## 11. Compatibility with the team protocol

So that the six branches can be merged into one comparison table, every member uses the **same protocol**:

* dataset WDBC, label `1 = malignant`;
* stratified 70/15/15 split, seeds 42 to 71;
* hyper-parameters tuned on the training part only; the test part is used once;
* same metrics (accuracy, precision, recall, F1, ROC-AUC, PR-AUC, FN, FP, time) and paired Wilcoxon tests.

The per-seed results of the main models are held in the notebook variable `R` (predicted probabilities on validation and test sets) and summarized in the table `TAB`.
