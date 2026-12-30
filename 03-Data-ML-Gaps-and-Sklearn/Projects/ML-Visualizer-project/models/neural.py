import numpy as np
from .base import IterativeModel
from .linear import sigmoid


class MLP(IterativeModel):
    task = "classification"

    def init_params(self):
        rng, d, h = np.random.default_rng(0), self.X.shape[1], self.special
        return [rng.normal(0, 0.5, (d, h)), np.zeros((1, h)),
                rng.normal(0, 0.5, (h, 1)), np.zeros((1, 1))]

    def forward(self, X):
        W1, b1, W2, b2 = self.params
        A = np.tanh(X @ W1 + b1)
        return A, sigmoid(A @ W2 + b2)

    def predict(self, X):
        return self.forward(X)[1]

    def loss_and_grad(self):
        A, p = self.forward(self.X)
        loss = -np.mean(self.y * np.log(p + 1e-9) + (1 - self.y) * np.log(1 - p + 1e-9))
        d2 = (p - self.y) / len(p)
        d1 = d2 @ self.params[2].T * (1 - A**2)
        return float(loss), [self.X.T @ d1, d1.sum(0, keepdims=True),
                             A.T @ d2, d2.sum(0, keepdims=True)]
