import numpy as np


def softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def get_scores(m, X):
    """Return (scores of shape n x classes, whether they are probabilities)."""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X), True
    if hasattr(m, "decision_function"):
        d = m.decision_function(X)
        return (np.c_[-d, d] if d.ndim == 1 else d), False
    kind = type(m).__name__
    if kind == "Logistic":
        return softmax(np.c_[X, np.ones(len(X))] @ m.W), True
    if kind == "NaiveBayes":
        d = np.log(2 * np.pi * m.var) + (X[:, None] - m.mu) ** 2 / m.var
        return softmax(m.prior - 0.5 * d.sum(2)), True
    if kind == "KNN":
        near = np.argsort(((X[:, None] - m.X[None]) ** 2).sum(2), 1)[:, :m.k]
        return m.Y[near].mean(1), True
    if kind == "Tree":
        return m.values(X), True
    if kind == "Forest":
        return sum(t.values(X) for t in m.trees) / len(m.trees), True
    if kind == "Boosting":
        return m.probabilities(m.start + m.lr * sum(t.values(X) for t in m.trees)), True
    if kind == "Baseline":
        return np.tile(m.mean, (len(X), 1)), True
    return m.kernel(X, m.X) @ m.beta.T, False  # SVM


def curves(positive, score):
    """ROC and precision-recall points for one class."""
    order = np.argsort(-score, kind="stable")
    positive, score = positive[order], score[order]
    last = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]  # handle ties
    tp = np.cumsum(positive)[last]
    fp = last + 1 - tp
    tpr, fpr = np.r_[0, tp / tp[-1]], np.r_[0, fp / fp[-1]]
    precision = tp / (tp + fp)
    auc = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    ap = np.sum(np.diff(tpr) * precision)
    return fpr, tpr, precision, auc, ap


def classification(y, pred, scores, probabilities, classes):
    labels = np.union1d(classes, y)
    cm = np.array([[np.sum((y == a) & (pred == b)) for b in labels] for a in labels])
    n, hit = cm.sum(), np.diag(cm)
    true, guessed = cm.sum(1), cm.sum(0)
    precision = hit / np.maximum(guessed, 1)
    recall = hit / np.maximum(true, 1)
    f1 = 2 * hit / np.maximum(true + guessed, 1)
    specificity = (n - true - guessed + hit) / np.maximum(n - true, 1)
    expected = true @ guessed / n**2
    spread = np.sqrt(float(n**2 - guessed @ guessed) * float(n**2 - true @ true))
    present = true > 0
    rows = {"Accuracy": hit.sum() / n,
            "Balanced accuracy": recall[present].mean(),
            "Precision (macro)": precision[present].mean(),
            "Recall (macro)": recall[present].mean(),
            "F1 (macro)": f1[present].mean(),
            "F1 (weighted)": f1 @ true / n,
            "Specificity (macro)": specificity[present].mean(),
            "MCC": (hit.sum() * n - true @ guessed) / spread if spread else 0.0,
            "Cohen kappa": (hit.sum() / n - expected) / (1 - expected) if expected < 1 else 0.0}
    lines = {}
    for i, c in enumerate(classes):
        positive = (y == c).astype(float)
        if 0 < positive.sum() < len(y):
            lines[f"class {c:g}"] = curves(positive, scores[:, i])
    if lines:
        rows["ROC AUC (macro)"] = np.mean([v[3] for v in lines.values()])
        rows["mAP (mean average precision)"] = np.mean([v[4] for v in lines.values()])
    if probabilities:
        onehot = (y[:, None] == classes[None]).astype(float)
        p = np.clip(scores, 1e-15, 1)
        rows["Log loss"] = -np.mean(np.sum(onehot * np.log(p), 1))
        rows["Brier score"] = np.mean(np.sum((scores - onehot) ** 2, 1))
    per = ["", "class  precision  recall   f1   support"]
    per += [f"{c:<6g} {p:9.3f} {r:7.3f} {f:6.3f} {s:6d}"
            for c, p, r, f, s in zip(labels, precision, recall, f1, true)]
    return rows, per, lines


def regression(y, pred, features):
    e, n = y - pred, len(y)
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(e**2) / total if total else 0.0
    rows = {"R2": r2,
            "Adjusted R2": 1 - (1 - r2) * (n - 1) / (n - features - 1)
            if n > features + 1 else float("nan"),
            "Explained variance": 1 - e.var() / y.var() if y.var() else 0.0,
            "MAE": np.abs(e).mean(), "MSE": np.mean(e**2), "RMSE": np.sqrt(np.mean(e**2)),
            "Median absolute error": np.median(np.abs(e)), "Max error": np.abs(e).max()}
    if np.all(y != 0):
        rows["MAPE %"] = 100 * np.mean(np.abs(e / y))
    return rows


def clustering(X, labels):
    groups = np.unique(labels)
    if not 2 <= len(groups) < len(X):
        return {}
    centers = np.array([X[labels == g].mean(0) for g in groups])
    sizes = np.array([(labels == g).sum() for g in groups])
    within = sum(((X[labels == g] - c) ** 2).sum() for g, c in zip(groups, centers))
    between = sizes @ ((centers - X.mean(0)) ** 2).sum(1)
    D = np.linalg.norm(X[:, None] - X[None], axis=2)
    s = []
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() < 2:
            s.append(0)
            continue
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == g].mean() for g in groups if g != labels[i])
        s.append((b - a) / max(a, b))
    scatter = np.array([np.linalg.norm(X[labels == g] - c, axis=1).mean()
                        for g, c in zip(groups, centers)])
    gap = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    np.fill_diagonal(gap, np.inf)
    return {"Silhouette (higher is better)": np.mean(s),
            "Davies-Bouldin (lower is better)":
                ((scatter[:, None] + scatter[None]) / gap).max(1).mean(),
            "Calinski-Harabasz (higher is better)":
                between * (len(X) - len(groups)) / (within * (len(groups) - 1)),
            "Inertia": within}
