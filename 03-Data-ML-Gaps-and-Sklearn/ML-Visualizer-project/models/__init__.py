from .linear import (LinearRegression, RidgeRegression,
                     PolynomialRegression, LogisticRegression)
from .neural import MLP
from .clustering import KMeans

MODELS = {
    "Linear Regression": LinearRegression,
    "Ridge Regression": RidgeRegression,
    "Polynomial Regression": PolynomialRegression,
    "Logistic Regression": LogisticRegression,
    "K-Means": KMeans,
    "Neural Network (MLP)": MLP,
}

from .wrappers import SK_MODELS
MODELS.update(SK_MODELS)
