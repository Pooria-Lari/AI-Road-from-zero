import numpy as np

SCALERS = ["None", "Standard", "MinMax", "Robust"]


class Scaler:
    def __init__(self, kind, X):
        self.center, self.scale = np.zeros(X.shape[1]), np.ones(X.shape[1])
        if kind == "Standard":
            self.center, self.scale = X.mean(0), X.std(0)
        elif kind == "MinMax":
            self.center, self.scale = X.min(0), np.ptp(X, axis=0)
        elif kind == "Robust":
            q1, med, q3 = np.percentile(X, [25, 50, 75], axis=0)
            self.center, self.scale = med, q3 - q1
        self.scale = np.where(self.scale == 0, 1, self.scale)

    def transform(self, X):
        return (X - self.center) / self.scale

    def inverse(self, X):
        return X * self.scale + self.center
