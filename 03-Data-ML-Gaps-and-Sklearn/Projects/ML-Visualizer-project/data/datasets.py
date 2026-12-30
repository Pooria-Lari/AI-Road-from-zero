import numpy as np

NAMES = ["linear_noisy", "linear_clean", "quadratic", "exponential", "sinusoidal",
         "outliers", "scaled", "random", "logistic_1d", "logistic_2d", "blobs", "moons"]


def make(kind, n=50, seed=42):
    rng = np.random.default_rng(seed)
    half = n // 2
    if kind == "logistic_2d":
        X = np.vstack([rng.normal(-1, 1, (half, 2)), rng.normal(1, 1, (n - half, 2))])
        return X, np.r_[np.zeros(half), np.ones(n - half)]
    if kind == "blobs":
        X = np.vstack([np.array(c) + rng.normal(0, 0.8, (n // 3, 2))
                       for c in ([-3, -3], [3, 3], [0, 4])])
        return X, np.zeros(len(X))
    if kind == "moons":
        a, b = np.linspace(0, np.pi, half), np.linspace(0, np.pi, n - half)
        X = np.vstack([np.c_[np.cos(a), np.sin(a)], np.c_[1 - np.cos(b), 0.5 - np.sin(b)]])
        return X + rng.normal(0, 0.1, X.shape), np.r_[np.zeros(half), np.ones(n - half)]
    if kind == "logistic_1d":
        x = rng.uniform(-5, 5, n)
        y = rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(1.5 * x + 0.3)))
    elif kind == "random":
        x, y = rng.uniform(0, 100, n), rng.uniform(0, 100, n)
    elif kind == "quadratic":
        x = np.linspace(-10, 10, n)
        y = 0.5 * x**2 + 2 * x + 1 + rng.normal(0, 3, n)
    elif kind == "exponential":
        x = np.linspace(1, 10, n)
        y = 2 * np.exp(0.4 * x) + rng.normal(0, 5, n)
    elif kind == "sinusoidal":
        x = np.linspace(0, 4 * np.pi, n)
        y = 10 * np.sin(x) + 5 + rng.normal(0, 1.5, n)
    elif kind == "scaled":
        x = np.linspace(1000, 5000, n)
        y = 0.002 * x + 0.5 + rng.normal(0, 0.3, n)
    elif kind == "linear_clean":
        x = np.linspace(1, 50, n)
        y = 2.5 * x - 4
    elif kind == "outliers":
        x = np.linspace(1, 50, n)
        y = 2 * x + 5 + rng.normal(0, 3, n)
        y[rng.choice(n, 5, replace=False)] += rng.choice([-40, 40], 5)
    else:
        x = np.linspace(1, 50, n)
        y = 3 * x + 7 + rng.normal(0, 8, n)
    return x.reshape(-1, 1), np.asarray(y, dtype=float)


def to_text(X, y):
    return (";".join(",".join(f"{v:.2f}" for v in r) for r in X),
            ",".join(f"{v:.2f}" for v in y))


def parse(x_text, y_text):
    X = np.array([[float(v) for v in r.split(",")] for r in x_text.strip().split(";")])
    y = np.array([float(v) for v in y_text.split(",")]).reshape(-1, 1)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    if not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Data contains NaN or infinity")
    return X, y


from .library import LIBRARY  # 38 extra datasets
_builtin = make
NAMES.extend(LIBRARY)


def make(kind, n=50, seed=42):
    return LIBRARY[kind](seed) if kind in LIBRARY else _builtin(kind, n, seed)
