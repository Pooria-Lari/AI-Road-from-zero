import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from models import backend
from models.toolkit import Pipe, SimpleImputer, StandardScaler, cross_val_score

# (model name in the main menu, name in the zoo, field, value, attribute), simplest first
CANDIDATES = [("Linear Regression", "Linear Regression", None, None, None),
              ("Logistic Regression", "Logistic Regression", None, None, None),
              ("Naive Bayes", "Naive Bayes", None, None, None)]
CANDIDATES += [("KNN", "KNN", "special", k, "k") for k in (15, 5, 1)]
CANDIDATES += [("Decision Tree", "Decision Tree", "special", d, "max_depth") for d in (2, 4, 8)]
CANDIDATES += [("SVM", "SVM", "alpha", c, "C") for c in (.1, 1, 100)]
CANDIDATES += [("Random Forest", "Random Forest", "special", 3, None),
               ("Gradient Boosting", "Gradient Boosting", "special", 5, None)]


def best_k(X):
    """Pick k by the silhouette score."""
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    scores = {}
    for k in range(2, 7):
        rng = np.random.default_rng(0)
        centers = X[[0]]
        for _ in range(k - 1):  # farthest point initialisation
            far = ((X[:, None] - centers) ** 2).sum(2).min(1).argmax()
            centers = np.vstack([centers, X[far]])
        for _ in range(30):
            labels = ((X[:, None] - centers) ** 2).sum(2).argmin(1)
            centers = np.array([X[labels == j].mean(0) if (labels == j).any()
                                else X[rng.integers(len(X))] for j in range(k)])
        s = []
        for i in range(len(X)):
            own = labels == labels[i]
            if own.sum() < 2:
                s.append(0)
                continue
            a = D[i, own].sum() / (own.sum() - 1)
            b = min(D[i, labels == j].mean() for j in set(labels) - {labels[i]})
            s.append((b - a) / max(a, b))
        scores[k] = np.mean(s)
    k = max(scores, key=scores.get)
    return k, scores[k]


def analyse(X, y):
    keep = ~np.isnan(y)
    X, y = X[keep], y[keep]
    if len(X) > 400:
        i = np.random.default_rng(0).choice(len(X), 400, replace=False)
        X, y = X[i], y[i]
    info = [f"Samples used: {len(X)}    Features: {X.shape[1]}",
            f"Missing values: {int(np.isnan(X).sum())}"]
    values, counts = np.unique(y, return_counts=True)
    if len(values) == 1:
        if X.shape[1] < 2:
            raise ValueError("No target and only one feature")
        k, score = best_k(np.where(np.isnan(X), np.nanmean(X, 0), X))
        info.append(f"No target: clustering. K-Means, k={k} (silhouette {score:.2f})")
        return info, ("K-Means", "special", k)
    classify = len(values) <= 10 and np.all(values % 1 == 0)
    info.append("Task: " + ("classification" if classify else "regression"))
    if classify:
        info.append(f"Smallest class: {counts.min() / len(y):.0%} of samples")
    folds = int(min(3, counts.min() if classify else len(y) // 2))
    if folds < 2:
        raise ValueError("Not enough samples per class")
    scoring = "f1_macro" if classify else "r2"
    task = "classification" if classify else "regression"
    results = []
    for menu, name, field, value, attr in CANDIDATES:
        zoo = backend.models(task, 5)
        if name == "SVM":
            name = "SVM (RBF)" if classify else "SVR (RBF)"
        if name not in zoo:
            continue
        model = zoo[name]
        if attr and hasattr(model, attr):
            model.set_params(**{attr: value})
        elif attr:
            continue
        pipe = Pipe(SimpleImputer(), StandardScaler(), model)
        score = cross_val_score(pipe, X, y, folds, scoring).mean()
        results.append((score, menu, field, value))
    top = max(r[0] for r in results)
    best = next(r for r in results if r[0] >= top - 0.01)
    info.append(f"\nTop results (CV {scoring}):")
    for score, menu, field, value in sorted(results, key=lambda r: -r[0])[:5]:
        info.append(f"  {score:.3f}  {menu}" + (f"  ({field}={value})" if field else ""))
    info.append(f"\nRecommended: {best[1]}" + (f" ({best[2]}={best[3]})" if best[2] else ""))
    info.append("(the simplest model within 0.01 of the best score)")
    if top < (0.5 if classify else 0.2):
        info.append("Warning: weak signal; no model fits this data well")
    return info, best[1:]


class Recommender(tk.Toplevel):
    def __init__(self, app, X, y):
        super().__init__(app.root)
        self.title("Auto Recommend")
        try:
            info, self.best = analyse(X, y.ravel())
        except ValueError as e:
            self.destroy()
            messagebox.showerror("Error", str(e))
            return
        self.app = app
        ttk.Label(self, text="\n".join(info), font=("Consolas", 11), padding=15).pack()
        ttk.Button(self, text="Apply to main screen", command=self.use).pack(pady=8)

    def use(self):
        model, field, value = self.best
        v = self.app.v
        v["model"].set(model)  # applies the preset first
        v["scaler"].set("Standard")
        if field:
            v[field].set(str(value))
        self.app.reset()
        self.destroy()
