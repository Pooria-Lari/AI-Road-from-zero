import numpy as np


class IterativeModel:
    task = "regression"

    def __init__(self, X, y, special=3, alpha=1.0):
        self.special, self.alpha, self.raw, self.y = special, alpha, X, y
        self.check()
        self.setup()
        self.X = self.features(X)
        self.params = self.init_params()

    def check(self):
        binary = np.isin(self.y, [0, 1]).all()
        if self.task == "regression" and binary:
            raise ValueError("This is a regression model; choose a dataset with continuous y")
        if self.task == "classification" and not binary:
            raise ValueError("Classification needs y values of 0 or 1")

    def setup(self):
        pass

    def features(self, X):
        return X

    def vector(self):
        return np.concatenate([p.ravel() for p in self.params])

    def load(self, vec):
        i = 0
        for p in self.params:
            p[...] = vec[i:i + p.size].reshape(p.shape)
            i += p.size
