import numpy as np
from .base import IterativeModel


class KMeans(IterativeModel):
    task = "clustering"

    def check(self):
        if self.raw.shape[1] < 2 or not 1 <= self.special <= len(self.raw):
            raise ValueError("K-Means needs at least 2 features and 1 <= k <= samples")

    def init_params(self):
        idx = np.random.default_rng(0).choice(len(self.X), self.special, replace=False)
        return [self.X[idx].copy()]

    def distances(self, X):
        return ((X[:, None] - self.params[0][None]) ** 2).sum(2)

    def predict(self, X):
        return self.distances(X).argmin(1)

    def loss_and_grad(self):
        d, c = self.distances(self.X), self.params[0]
        labels, grad = d.argmin(1), np.zeros_like(c)
        for j in range(len(c)):
            if (labels == j).any():
                grad[j] = 2 * (c[j] - self.X[labels == j].mean(0))
        return float(d.min(1).mean()), [grad]
