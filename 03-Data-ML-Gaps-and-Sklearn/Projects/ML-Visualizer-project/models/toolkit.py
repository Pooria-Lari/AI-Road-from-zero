import copy
from types import SimpleNamespace
import numpy as np
from preprocessing.transforms import Scaler


class SimpleImputer:
    def __init__(self, strategy="mean"):
        self.stat = np.nanmedian if strategy == "median" else np.nanmean

    def fit(self, X, y=None):
        self.fill = self.stat(X, axis=0)

    def transform(self, X):
        return np.where(np.isnan(X), self.fill, X)


class Scale:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y=None):
        self.s = Scaler(self.kind, X)

    def transform(self, X):
        return self.s.transform(X)


def StandardScaler():
    return Scale("Standard")


def MinMaxScaler():
    return Scale("MinMax")


def RobustScaler():
    return Scale("Robust")


class PCA:
    def __init__(self, k):
        self.k = k

    def fit(self, X, y=None):
        if self.k > X.shape[1]:
            raise ValueError("PCA components exceed the number of features")
        self.mean = X.mean(0)
        self.V = np.linalg.svd(X - self.mean, full_matrices=False)[2][:self.k]

    def transform(self, X):
        return (X - self.mean) @ self.V.T


class Pipe:
    def __init__(self, *steps):
        *self.steps, self.model = steps

    def fit(self, X, y):
        for step in self.steps:
            step.fit(X)
            X = step.transform(X)
        self.model.fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        for step in self.steps:
            X = step.transform(X)
        return self.model.predict(X)


make_pipeline = Pipe


def split_indices(y, parts, stratify, seed=42):
    """Assign every row to one of `parts` folds."""
    rng, fold = np.random.default_rng(seed), np.zeros(len(y), int)
    groups = [np.flatnonzero(y == c) for c in np.unique(y)] if stratify else [np.arange(len(y))]
    for g in groups:
        fold[rng.permutation(g)] = np.arange(len(g)) % parts
    return fold


def train_test_split(X, y, test_size, random_state=42, stratify=None):
    fold = split_indices(y, max(2, round(1 / test_size)), stratify is not None, random_state)
    test = fold == 0
    return X[~test], X[test], y[~test], y[test]


def accuracy_score(y, p):
    return float(np.mean(y == p))


def confusion_matrix(y, p, labels):
    return np.array([[np.sum((y == a) & (p == b)) for b in labels] for a in labels])


def per_class(y, p):
    cm = confusion_matrix(y, p, np.union1d(y, p))
    hit = np.diag(cm)
    precision = hit / np.maximum(cm.sum(0), 1)
    recall = hit / np.maximum(cm.sum(1), 1)
    return precision, recall, 2 * hit / np.maximum(cm.sum(0) + cm.sum(1), 1)


def precision_score(y, p, **_):
    return per_class(y, p)[0].mean()


def recall_score(y, p, **_):
    return per_class(y, p)[1].mean()


def f1_score(y, p, **_):
    return per_class(y, p)[2].mean()


def r2_score(y, p):
    total = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / total) if total else 0.0


def mean_absolute_error(y, p):
    return float(np.mean(np.abs(y - p)))


def mean_squared_error(y, p):
    return float(np.mean((y - p) ** 2))


def cross_val_score(pipe, X, y, cv, scoring):
    classify = scoring == "f1_macro"
    score = f1_score if classify else r2_score
    fold = split_indices(y, cv, classify)
    return np.array([score(y[fold == i], copy.deepcopy(pipe).fit(X[fold != i], y[fold != i])
                           .predict(X[fold == i])) for i in range(cv)])


def permutation_importance(pipe, X, y, n_repeats=5, random_state=0):
    score = accuracy_score if pipe.model.classify else r2_score
    rng, base = np.random.default_rng(random_state), score(y, pipe.predict(X))
    result = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[:, j] = rng.permutation(shuffled[:, j])
            result[j] += (base - score(y, pipe.predict(shuffled))) / n_repeats
    return SimpleNamespace(importances_mean=result)
