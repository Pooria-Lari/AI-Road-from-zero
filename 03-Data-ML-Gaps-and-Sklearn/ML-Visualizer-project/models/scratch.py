import numpy as np


class Model:
    def __init__(self, classify, **params):
        self.classify = classify
        self.__dict__.update(params)

    def set_params(self, **params):
        self.__dict__.update(params)

    def onehot(self, y):
        self.classes, idx = np.unique(y, return_inverse=True)
        return np.eye(len(self.classes))[idx]

    def decide(self, scores):
        return self.classes[scores.argmax(1)] if self.classify else scores[:, 0]

    def target(self, y):
        return self.onehot(y) if self.classify else y[:, None]


class Baseline(Model):
    def fit(self, X, y):
        self.mean = self.target(y).mean(0)
        return self

    def predict(self, X):
        return self.decide(np.tile(self.mean, (len(X), 1)))


class Linear(Model):
    """Least squares; alpha > 0 gives Ridge (bias is not penalised)."""
    alpha = 0.0

    def fit(self, X, y):
        self.mx, self.my = X.mean(0), y.mean()
        Z = X - self.mx
        penalty = np.sqrt(self.alpha) * np.eye(X.shape[1])
        self.w = np.linalg.lstsq(np.vstack([Z, penalty]),
                                 np.r_[y - self.my, np.zeros(X.shape[1])], rcond=None)[0]
        return self

    def predict(self, X):
        return (X - self.mx) @ self.w + self.my


class Lasso(Linear):
    """Coordinate descent with soft thresholding."""
    alpha = 0.1

    def fit(self, X, y):
        self.mx, self.my = X.mean(0), y.mean()
        Z, r = X - self.mx, y - self.my
        self.w, norm = np.zeros(X.shape[1]), (Z**2).mean(0)
        for _ in range(200):
            for j in np.flatnonzero(norm):
                rho = Z[:, j] @ r / len(y) + norm[j] * self.w[j]
                new = np.sign(rho) * max(abs(rho) - self.alpha, 0) / norm[j]
                r = r - Z[:, j] * (new - self.w[j])
                self.w[j] = new
        return self


class Logistic(Model):
    def fit(self, X, y):
        Y = self.onehot(y)
        A = np.c_[X, np.ones(len(X))]
        self.W = np.zeros((A.shape[1], Y.shape[1]))
        step = 1 / (np.linalg.norm(A, 2) ** 2 / len(A) + 1e-12)
        for _ in range(1000):
            z = A @ self.W
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            self.W -= step * A.T @ (p - Y) / len(A)
        return self

    def predict(self, X):
        return self.decide(np.c_[X, np.ones(len(X))] @ self.W)


class NaiveBayes(Model):
    def fit(self, X, y):
        Y = self.onehot(y).astype(bool)
        smooth = 1e-9 * X.var(0).max() + 1e-12
        self.mu = np.array([X[m].mean(0) for m in Y.T])
        self.var = np.array([X[m].var(0) for m in Y.T]) + smooth
        self.prior = np.log(Y.mean(0))
        return self

    def predict(self, X):
        d = np.log(2 * np.pi * self.var) + (X[:, None] - self.mu) ** 2 / self.var
        return self.decide(self.prior - 0.5 * d.sum(2))


class KNN(Model):
    k = 5

    def fit(self, X, y):
        self.X, self.Y = X, self.target(y)
        return self

    def predict(self, X):
        out, k = [], min(self.k, len(self.X))
        for i in range(0, len(X), 200):
            d = ((X[i:i + 200, None] - self.X[None]) ** 2).sum(2)
            out.append(self.Y[np.argsort(d, 1)[:, :k]].mean(1))
        return self.decide(np.vstack(out))


class Tree(Model):
    """CART. SSE on one-hot targets is equivalent to the Gini criterion."""
    max_depth, max_features, seed = 5, None, 0

    def fit(self, X, y):
        self.rng = np.random.default_rng(self.seed)
        self.root = self.build(X, self.target(y), 0)
        return self

    def build(self, X, Y, depth):
        leaf = Y.mean(0)
        if depth >= self.max_depth or len(Y) < 2 or np.ptp(Y, axis=0).max() == 0:
            return leaf
        d = X.shape[1]
        features = self.rng.choice(d, self.max_features or d, replace=False)
        total, n = Y.sum(0), len(Y)
        best, split = (total**2).sum() / n + 1e-12, None
        for j in features:
            order = np.argsort(X[:, j])
            x, left = X[order, j], np.cumsum(Y[order], 0)[:-1]
            nl = np.arange(1, n)
            gain = (left**2).sum(1) / nl + ((total - left) ** 2).sum(1) / (n - nl)
            gain[x[1:] == x[:-1]] = -np.inf
            i = gain.argmax()
            if gain[i] > best:
                best, split = gain[i], (j, (x[i] + x[i + 1]) / 2)
        if split is None:
            return leaf
        j, t = split
        m = X[:, j] <= t
        return (j, t, self.build(X[m], Y[m], depth + 1), self.build(X[~m], Y[~m], depth + 1))

    def values(self, X):
        out = []
        for row in X:
            node = self.root
            while isinstance(node, tuple):
                node = node[2] if row[node[0]] <= node[1] else node[3]
            out.append(node)
        return np.array(out)

    def predict(self, X):
        return self.decide(self.values(X))


class Forest(Model):
    n_trees = 30

    def fit(self, X, y):
        Y = self.target(y)
        rng, self.trees = np.random.default_rng(0), []
        k = max(1, int(X.shape[1] ** 0.5)) if self.classify else None
        for s in range(self.n_trees):
            i = rng.integers(0, len(X), len(X))
            tree = Tree(False, max_depth=8, max_features=k, seed=s)
            tree.rng = np.random.default_rng(s)
            tree.root = tree.build(X[i], Y[i], 0)
            self.trees.append(tree)
        return self

    def predict(self, X):
        return self.decide(sum(t.values(X) for t in self.trees) / self.n_trees)


class Boosting(Model):
    rounds, lr = 50, 0.1

    def probabilities(self, F):
        if not self.classify:
            return F
        p = np.exp(F - F.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)

    def fit(self, X, y):
        Y = self.target(y)
        self.start = np.log(Y.mean(0)) if self.classify else Y.mean(0)
        F, self.trees = np.tile(self.start, (len(X), 1)), []
        for _ in range(self.rounds):
            tree = Tree(False, max_depth=3)
            tree.rng = np.random.default_rng(0)
            tree.root = tree.build(X, Y - self.probabilities(F), 0)
            F += self.lr * tree.values(X)
            self.trees.append(tree)
        return self

    def predict(self, X):
        F = self.start + self.lr * sum(t.values(X) for t in self.trees)
        return self.decide(F)


class SVM(Model):
    """RBF kernel, dual coordinate descent; the bias is folded into the kernel (K + 1).
    Classification is one-vs-rest; regression uses the epsilon-insensitive loss."""
    C, eps, limit = 10.0, 0.1, 1500

    def kernel(self, A, B):
        d = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
        return np.exp(-self.gamma * np.maximum(d, 0)) + 1

    def fit(self, X, y):
        if len(X) > self.limit:
            i = np.random.default_rng(0).choice(len(X), self.limit, replace=False)
            X, y = X[i], y[i]
        self.X = X
        self.gamma = 1 / (X.shape[1] * X.var() + 1e-12)
        K = self.kernel(X, X)
        if self.classify:
            targets = 2 * self.onehot(y).T - 1
        else:
            self.my, self.sy = y.mean(), y.std() or 1
            targets = [(y - self.my) / self.sy]
        self.beta = np.array([self.solve(K, t) for t in targets])
        return self

    def solve(self, K, t):
        beta, f = np.zeros(len(t)), np.zeros(len(t))
        for _ in range(40):
            for i in range(len(t)):
                if self.classify:
                    a = np.clip(beta[i] * t[i] - (t[i] * f[i] - 1) / K[i, i], 0, self.C)
                    new = a * t[i]
                else:
                    z = beta[i] - (f[i] - t[i]) / K[i, i]
                    new = np.sign(z) * max(abs(z) - self.eps / K[i, i], 0)
                    new = np.clip(new, -self.C, self.C)
                f += (new - beta[i]) * K[:, i]
                beta[i] = new
        return beta

    def predict(self, X):
        scores = self.kernel(X, self.X) @ self.beta.T
        if self.classify:
            return self.decide(scores)
        return scores[:, 0] * self.sy + self.my


def models(task, k):
    c = task == "classification"
    zoo = {"Baseline": Baseline(c)}
    if c:
        zoo.update({"Logistic Regression": Logistic(c), "Naive Bayes": NaiveBayes(c)})
    else:
        zoo.update({"Linear Regression": Linear(c), "Ridge": Linear(c, alpha=1.0),
                    "Lasso": Lasso(c)})
    zoo.update({"KNN": KNN(c, k=k), "Decision Tree": Tree(c),
                "SVM (RBF)" if c else "SVR (RBF)": SVM(c),
                "Random Forest": Forest(c), "Gradient Boosting": Boosting(c)})
    return zoo
