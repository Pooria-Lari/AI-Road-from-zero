import numpy as np
from .base import IterativeModel


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


class LinearRegression(IterativeModel):
    penalty = 0.0

    def init_params(self):
        return [np.zeros((self.X.shape[1], 1)), np.zeros((1, 1))]

    def predict(self, X):
        w, b = self.params
        return self.features(X) @ w + b

    def loss_and_grad(self):
        w, b = self.params
        err = self.X @ w + b - self.y
        loss = np.mean(err**2) + self.penalty * np.sum(w**2)
        dw = 2 / len(err) * self.X.T @ err + 2 * self.penalty * w
        return float(loss), [dw, 2 * err.mean(keepdims=True)]


class RidgeRegression(LinearRegression):
    def setup(self):
        self.penalty = self.alpha


class PolynomialRegression(LinearRegression):
    def check(self):
        super().check()
        if self.raw.shape[1] != 1 or self.special < 1:
            raise ValueError("Polynomial needs one feature and degree >= 1")

    def setup(self):
        lo, hi = self.raw.min(), self.raw.max()
        self.mid, self.half = (hi + lo) / 2, (hi - lo) / 2 or 1

    def features(self, X):
        x = (X - self.mid) / self.half
        return np.hstack([x**k for k in range(1, self.special + 1)])


class LogisticRegression(LinearRegression):
    task = "classification"

    def predict(self, X):
        return sigmoid(super().predict(X))

    def loss_and_grad(self):
        w, b = self.params
        p = sigmoid(self.X @ w + b)
        loss = -np.mean(self.y * np.log(p + 1e-9) + (1 - self.y) * np.log(1 - p + 1e-9))
        err = (p - self.y) / len(p)
        return float(loss), [self.X.T @ err, err.sum(keepdims=True)]
