import numpy as np
from .transforms import Scaler

MISSING = ["Drop rows", "Mean", "Median"]
OUTLIERS = ["None", "IQR"]
PCA = ["None", "1", "2"]


class Pipeline:
    """Everything is fitted on the training set only.

    "View" space is what gets plotted: original units, or PCA components.
    """

    def __init__(self, X, y, missing, outliers, scaler, pca, test_size):
        if not 0 <= test_size < 0.9:
            raise ValueError("Test size must be between 0 and 0.9")
        keep = ~np.isnan(y[:, 0])
        if missing == "Drop rows":
            keep &= ~np.isnan(X).any(1)
        X, y = X[keep], y[keep]
        if len(X) < 4:
            raise ValueError("Too few rows left after removing missing values")

        order = np.random.default_rng(42).permutation(len(X))
        n_test = int(round(len(X) * test_size))
        test, train = order[:n_test], order[n_test:]
        stat = np.nanmedian if missing == "Median" else np.nanmean
        self.fill = stat(X[train], axis=0)
        if np.isnan(self.fill).any():
            raise ValueError("A column has no values")
        X = np.where(np.isnan(X), self.fill, X)
        Xtr, ytr = X[train], y[train]

        if outliers == "IQR":
            q1, q3 = np.percentile(Xtr, [25, 75], axis=0)
            margin = 1.5 * (q3 - q1)
            ok = ((Xtr >= q1 - margin) & (Xtr <= q3 + margin) | (margin == 0)).all(1)
            Xtr, ytr = Xtr[ok], ytr[ok]
        self.removed = len(train) - len(Xtr)

        self.scaler = Scaler(scaler, Xtr)
        self.components = None
        Xte = X[test]
        if pca != "None":
            k = int(pca)
            if k > X.shape[1]:
                raise ValueError("PCA components exceed the number of features")
            Z = self.scaler.transform(Xtr)
            self.mean = Z.mean(0)
            self.components = np.linalg.svd(Z - self.mean, full_matrices=False)[2][:k]
            Xtr, Xte = self.project(Xtr), self.project(Xte)
        self.train, self.test = (Xtr, ytr), (Xte, y[test])

    def project(self, X):
        return (self.scaler.transform(X) - self.mean) @ self.components.T

    def transform(self, view):
        return view if self.components is not None else self.scaler.transform(view)

    def inverse(self, Z):
        return Z if self.components is not None else self.scaler.inverse(Z)
