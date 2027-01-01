"""AdaBoost-ANN on the group's 30 splits (seeds 42-71).

Reproduces the main comparison table of the notebook (section B4) in one to two minutes:
IANN, AdaBoost-stumps, AdaBoost-ANN (untuned) and AdaBoost-ANN (Taguchi).
The functions and classes are copied unchanged from Week12_AdaBoostANN_Taguchi_v2.ipynb.

Usage:   python adaboost_ann_30_splits.py
Output:  results/adaboost_ann_30_splits.csv (one row per model and split)
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier          # only for the group's IANN (reference model)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
N_RUNS, BASE_SEED = 30, 42

# Configuration selected by Taguchi L9 (experiment 8, notebook section B3.1)
TAGUCHI_CFG = dict(n_hidden=10, n_estimators=25, shrinkage=0.1, epochs=100)
CONFIGS = {'AdaBoost-stumps (classical)': dict(base='stump', n_estimators=50, shrinkage=1.0),
           'AdaBoost-ANN (untuned)':      dict(n_hidden=2, n_estimators=50, shrinkage=1.0, epochs=50),
           'AdaBoost-ANN (Taguchi)':      TAGUCHI_CFG}


# ---------- Group protocol: splits, metrics, IANN ----------
def three_way_split(X, y, seed):
    X_tv, X_te, y_tv, y_te = train_test_split(X, y, test_size=0.15, stratify=y, random_state=seed)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tv, y_tv, test_size=0.1765, stratify=y_tv, random_state=seed)
    return X_tr, X_va, X_te, y_tr, y_va, y_te

def metrics(y_true, y_pred, y_prob):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    return {'accuracy': accuracy_score(y_true, y_pred),
            'sensitivity': tp/(tp+fn) if (tp+fn) else np.nan, 'specificity': tn/(tn+fp) if (tn+fp) else np.nan,
            'precision': precision_score(y_true, y_pred, zero_division=0), 'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_prob), 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp}

def train_iann(X_tr, y_tr, seed):
    scaler = StandardScaler(); Xtr = scaler.fit_transform(X_tr)
    model = MLPClassifier(hidden_layer_sizes=(15,), activation='logistic', solver='adam',
                          learning_rate_init=0.0005, max_iter=2500, alpha=0.0001, random_state=seed)
    model.fit(Xtr, y_tr)
    return model, scaler

class IANNWrap:                                   # keeps a trained IANN + its scaler, same interface as AdaBoostANN
    def __init__(self, model, scaler): self.model, self.scaler = model, scaler
    def predict_proba1(self, X): return self.model.predict_proba(self.scaler.transform(X))[:, 1]


# ---------- Hand-written weak learner ----------
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

class WeakANN:
    def __init__(self, n_hidden=2, epochs=50, lr=0.5, seed=0):
        self.h, self.epochs, self.lr, self.seed = n_hidden, epochs, lr, seed
    def _init(self, d):
        rng = np.random.RandomState(self.seed)
        lim1 = np.sqrt(6 / (d + self.h)); lim2 = np.sqrt(6 / (self.h + 1))
        self.W1 = rng.uniform(-lim1, lim1, (d, self.h)); self.b1 = np.zeros(self.h)
        self.W2 = rng.uniform(-lim2, lim2, (self.h, 1)); self.b2 = np.zeros(1)
    def forward(self, X):
        A1 = sigmoid(X @ self.W1 + self.b1)
        p = sigmoid(A1 @ self.W2 + self.b2).ravel()
        return A1, p
    def loss(self, X, y, w):
        _, p = self.forward(X); p = np.clip(p, 1e-12, 1-1e-12)
        return np.sum(w * -(y*np.log(p) + (1-y)*np.log(1-p))) / np.sum(w)
    def gradients(self, X, y, w):
        A1, p = self.forward(X)
        dZ2 = (w * (p - y) / np.sum(w))[:, None]
        dW2 = A1.T @ dZ2; db2 = dZ2.sum(0)
        dZ1 = (dZ2 @ self.W2.T) * A1 * (1 - A1)
        dW1 = X.T @ dZ1; db1 = dZ1.sum(0)
        return dW1, db1, dW2, db2
    def fit(self, X, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self._init(X.shape[1]); self.loss_curve = []
        for _ in range(self.epochs):
            dW1, db1, dW2, db2 = self.gradients(X, y, w)
            self.W1 -= self.lr*dW1; self.b1 -= self.lr*db1
            self.W2 -= self.lr*dW2; self.b2 -= self.lr*db2
            self.loss_curve.append(self.loss(X, y, w))
        return self
    def predict_proba1(self, X): return self.forward(X)[1]
    def predict(self, X): return (self.predict_proba1(X) >= 0.5).astype(int)


# ---------- Hand-written stump and AdaBoost.M1 ----------
class WeightedStump:
    # Depth-1 tree written by hand (weak learner of the classical AdaBoost baseline, B4)
    def fit(self, X, y, sample_weight):
        w = sample_weight / sample_weight.sum()
        best = (np.inf, 0, 0.0, 1)
        for j in range(X.shape[1]):
            order = np.argsort(X[:, j]); xs, ys, ws = X[order, j], y[order], w[order]
            pos_left = np.cumsum(ws * (ys == 1)); neg_left = np.cumsum(ws * (ys == 0))
            err = pos_left + (neg_left[-1] - neg_left)     # rule "x > t -> malignant"
            for pol, e in [(1, err), (-1, 1 - err)]:        # pol = -1: rule "x <= t -> malignant"
                valid = np.r_[xs[1:] != xs[:-1], False]    # cut only between two different values
                e = np.where(valid, e, np.inf); k = int(np.argmin(e))
                if e[k] < best[0]:
                    best = (e[k], j, (xs[k] + xs[k + 1]) / 2, pol)
        _, self.feature, self.threshold, self.polarity = best
        return self
    def predict(self, X):
        right = X[:, self.feature] > self.threshold
        return (right if self.polarity == 1 else ~right).astype(int)

class AdaBoostANN:
    # AdaBoost.M1 by re-weighting, written by hand. Weak learner: WeakANN (or a stump for the baseline)
    # Edge cases (see B2 "Edge cases" and the unit checks in B2.1b):
    #   - weighted error >= 0.5 -> stop; if this happens for the FIRST learner, there is no model -> clear error
    #   - the error used in alpha is floored at 1/(2n) -> alpha <= eta*ln(2n-1) (no vote of eta*23 any more)
    #   - weighted error == 0 -> learner kept with that capped vote, then stop (the weights could not change any more)
    def __init__(self, n_hidden=2, n_estimators=50, shrinkage=1.0, epochs=50, seed=0, base='ann', noise_std=0.0, lr=0.5):
        # lr = 0.5 is the ANN learning rate chosen in B1.2 (LR_ANN), now an explicit parameter instead of a hidden global
        self.n_hidden, self.M, self.eta, self.epochs, self.lr = n_hidden, n_estimators, shrinkage, epochs, lr
        self.seed, self.base, self.noise_std = seed, base, noise_std      # noise_std > 0: noise injection (B7.2)

    def _new_learner(self, rng):
        if self.base == 'stump':
            return WeightedStump()
        return WeakANN(n_hidden=self.n_hidden, epochs=self.epochs, lr=self.lr, seed=rng.randint(1_000_000))

    def fit(self, X, y):
        rng = np.random.RandomState(self.seed)                      # stream 1: initial weights of the ANNs (same as before)
        rng_noise = np.random.default_rng([self.seed, 1])           # stream 2: noise injection only -> does not change stream 1
        self.scaler = StandardScaler().fit(X)                       # fitted on training data only
        Xs, n = self.scaler.transform(X), len(y)
        err_floor = 1 / (2 * n)                                     # half a patient at uniform weight
        w = np.full(n, 1 / n)                                       # 1. equal weights
        self.learners, self.alphas, self.errors = [], [], []
        self.stop_reason = f'reached n_estimators = {self.M}'
        for m in range(self.M):
            X_fit = Xs + rng_noise.normal(0, self.noise_std, Xs.shape) if self.noise_std > 0 else Xs
            h = self._new_learner(rng).fit(X_fit, y, sample_weight=w)   # 2a. train on weighted patients
            miss = (h.predict(Xs) != y)
            err = np.sum(w * miss)                                  # 2b. weighted error
            if err >= 0.5:                                          # not better than chance -> stop
                self.stop_reason = f'learner {m+1}: weighted error {err:.3f} >= 0.5'
                break
            e = max(err, err_floor)
            alpha = self.eta * np.log((1 - e) / e)                  # 2c. vote of this learner (capped)
            self.learners.append(h); self.alphas.append(alpha); self.errors.append(err)
            if err == 0:                                            # perfect learner: weights would stay identical
                self.stop_reason = f'learner {m+1}: weighted error 0 (perfect on training data)'
                break
            w = w * np.exp(alpha * miss); w = w / w.sum()           # 2d. wrong patients get heavier
        if not self.learners:
            raise RuntimeError(f'AdaBoostANN: no usable weak learner ({self.stop_reason}). The first learner is not '
                               'better than chance: use a stronger weak learner (more neurons / epochs) or check the labels.')
        self.final_w = w                                            # used in XAI (B6.2)
        self.alphas = np.array(self.alphas)
        return self

    def _votes(self, X):                                            # (M, n) matrix of +1 / -1 votes
        Xs = self.scaler.transform(X)
        return np.array([2 * h.predict(Xs) - 1 for h in self.learners])

    def predict_proba1(self, X):                                    # 3. weighted vote, rescaled to [0, 1] (a score, not a probability)
        return (self.alphas @ self._votes(X) / self.alphas.sum() + 1) / 2

    def staged_scores(self, X):                                     # score after 1, 2, ..., M learners
        cum = np.cumsum(self.alphas[:, None] * self._votes(X), axis=0)
        return (cum / np.cumsum(self.alphas)[:, None] + 1) / 2

    def predict(self, X, threshold=0.5):
        return (self.predict_proba1(X) >= threshold).astype(int)


# ---------- Comparison on the 30 test sets ----------
def main():
    bc = load_breast_cancer()                             # WDBC copy shipped with scikit-learn
    X, y = bc.data.astype(float), (bc.target == 0).astype(int)      # 1 = malignant, 0 = benign
    rows = []
    for run in range(N_RUNS):
        seed = BASE_SEED + run
        X_tr, X_va, X_te, y_tr, y_va, y_te = three_way_split(X, y, seed)
        fitted = {'IANN': IANNWrap(*train_iann(X_tr, y_tr, seed)),
                  **{k: AdaBoostANN(seed=seed, **cfg).fit(X_tr, y_tr) for k, cfg in CONFIGS.items()}}
        for name, model in fitted.items():
            p = model.predict_proba1(X_te)
            rows.append({'model': name, 'run': run + 1, 'seed': seed, **metrics(y_te, (p >= 0.5).astype(int), p)})
        print(f'split {run + 1:2d}/{N_RUNS} done', flush=True)
    res = pd.DataFrame(rows)

    out = Path(__file__).resolve().parent / 'results' / 'adaboost_ann_30_splits.csv'
    out.parent.mkdir(exist_ok=True)
    res.round(6).to_csv(out, index=False)

    summary = res.groupby('model', sort=False).agg(
        accuracy=('accuracy', 'mean'), std=('accuracy', 'std'), sensitivity=('sensitivity', 'mean'),
        specificity=('specificity', 'mean'), auc=('roc_auc', 'mean'), FN=('fn', 'sum'), FP=('fp', 'sum'))
    summary[['accuracy', 'std', 'sensitivity', 'specificity', 'auc']] *= 100
    print('\n' + summary.round(2).to_string())
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()
