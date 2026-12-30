from functools import partial
import numpy as np
from .backend import models


class SkModel:
    """One-shot fit with the same interface as the animated models."""
    one_shot = True

    def __init__(self, name, X, y, special=3, alpha=1.0):
        t = y.ravel()
        self.task = "classification" if np.isin(t, [0, 1]).all() else "regression"
        self.special = special
        if name == "SVM" and self.task == "regression":
            name = "SVR (RBF)"
        elif name == "SVM":
            name = "SVM (RBF)"
        zoo = models(self.task, min(max(special, 1), len(t)))
        if name not in zoo:
            raise ValueError(f"{name} is not available for {self.task} data")
        self.model = zoo[name]
        if name == "Decision Tree":
            self.model.set_params(max_depth=max(special, 1))
        if name.startswith("SVM") and hasattr(self.model, "C"):
            self.model.set_params(C=max(alpha, 1e-3))
        for attr in ("n_trees", "rounds", "n_estimators"):
            if hasattr(self.model, attr):
                self.model.set_params(**{attr: 10 * max(special, 1)})
        self.X, self.y = X, y
        self.model.fit(X, t)

    def predict(self, X):
        return self.model.predict(X).reshape(-1, 1)

    def loss_and_grad(self):
        error = self.predict(self.X) - self.y
        return float(np.mean(error**2)), [np.zeros(1)]

    def vector(self):
        return np.zeros(1)

    def load(self, vec):
        pass


SK_MODELS = {name: partial(SkModel, name) for name in
             ["KNN", "Naive Bayes", "Decision Tree", "SVM", "Random Forest",
              "Gradient Boosting", "Lasso"]}
