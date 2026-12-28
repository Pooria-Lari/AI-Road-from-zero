import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import json


# ============================================================
#                     ابزارهای کمکی
# ============================================================

def fmt(v, digits=6):
    try:
        v = float(v)
    except Exception:
        return str(v)
    if not np.isfinite(v):
        return "NaN/Inf"
    if abs(v) >= 1e6 or (0 < abs(v) < 1e-4):
        return f"{v:.{max(2, digits-2)}e}"
    return f"{v:.{digits}f}"


# ============================================================
#                     تولید دیتاست‌های آماده
# ============================================================

def make_dataset(kind="linear_noisy", n=50, seed=42):
    rng = np.random.default_rng(seed)

    if kind == "linear_noisy":
        x = np.linspace(1, 50, n)
        y = 3 * x + 7 + rng.normal(0, 8, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "linear_clean":
        x = np.linspace(1, 50, n)
        y = 2.5 * x - 4
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "quadratic":
        x = np.linspace(-10, 10, n)
        y = 0.5 * x ** 2 + 2 * x + 1 + rng.normal(0, 3, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "exponential":
        x = np.linspace(1, 10, n)
        y = 2 * np.exp(0.4 * x) + rng.normal(0, 5, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "sinusoidal":
        x = np.linspace(0, 4 * np.pi, n)
        y = 10 * np.sin(x) + 5 + rng.normal(0, 1.5, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "outliers":
        x = np.linspace(1, 50, n)
        y = 2 * x + 5 + rng.normal(0, 3, n)
        idx = rng.choice(n, 5, replace=False)
        y[idx] += rng.choice([-40, 40], 5)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "scaled":
        x = np.linspace(1000, 5000, n)
        y = 0.002 * x + 0.5 + rng.normal(0, 0.3, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "random":
        x = rng.uniform(0, 100, n)
        y = rng.uniform(0, 100, n)
        return x.reshape(-1, 1), y.reshape(-1, 1), "regression"
    elif kind == "logistic_1d":
        x = rng.uniform(-5, 5, n)
        p = 1 / (1 + np.exp(-(1.5 * x + 0.3)))
        y = (rng.uniform(0, 1, n) < p).astype(float)
        return x.reshape(-1, 1), y.reshape(-1, 1), "classification"
    elif kind == "logistic_2d":
        x1 = rng.normal(-1, 1, n // 2)
        x2 = rng.normal(-1, 1, n // 2)
        x3 = rng.normal(1, 1, n - n // 2)
        x4 = rng.normal(1, 1, n - n // 2)
        X = np.vstack([np.column_stack([x1, x2]), np.column_stack([x3, x4])])
        y = np.concatenate([np.zeros(n // 2), np.ones(n - n // 2)]).reshape(-1, 1)
        return X, y, "classification"
    elif kind == "blobs":
        centers = np.array([[-3, -3], [3, 3], [0, 4]])
        X = np.vstack([c + rng.normal(0, 0.8, (n // 3, 2)) for c in centers])
        return X, np.zeros((X.shape[0], 1)), "clustering"
    elif kind == "moons":
        t1 = np.linspace(0, np.pi, n // 2)
        t2 = np.linspace(0, np.pi, n - n // 2)
        X = np.vstack([
            np.column_stack([np.cos(t1), np.sin(t1)]),
            np.column_stack([1 - np.cos(t2), 1 - np.sin(t2) - 0.5])
        ])
        X += rng.normal(0, 0.1, X.shape)
        y = np.concatenate([np.zeros(n // 2), np.ones(n - n // 2)]).reshape(-1, 1)
        return X, y, "classification"
    else:
        raise ValueError(kind)


def to_csv_strings(X, y):
    Xs = ";".join(",".join(f"{v:.2f}" for v in row) for row in X)
    ys = ",".join(f"{v:.2f}" for v in y.flatten())
    return Xs, ys


def parse_X(text):
    rows = text.strip().split(";")
    data = []
    for r in rows:
        data.append([float(v) for v in r.split(",")])
    return np.array(data)


def parse_y(text):
    return np.array([float(v) for v in text.split(",")]).reshape(-1, 1)


# ============================================================
#                      هسته‌ی محاسباتی
# ============================================================

class Optimizer:
    def __init__(self, name, shape, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.name = name
        self.lr = lr
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.v = np.zeros(shape)
        self.s = np.zeros(shape)
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        if self.name == "GD":
            return params - self.lr * grads
        if self.name == "Momentum":
            self.v = self.beta1 * self.v + self.lr * grads
            return params - self.v
        if self.name == "RMSProp":
            self.s = self.beta2 * self.s + (1 - self.beta2) * grads ** 2
            return params - self.lr * grads / (np.sqrt(self.s) + self.eps)
        if self.name == "Adam":
            self.v = self.beta1 * self.v + (1 - self.beta1) * grads
            self.s = self.beta2 * self.s + (1 - self.beta2) * grads ** 2
            v_hat = self.v / (1 - self.beta1 ** self.t)
            s_hat = self.s / (1 - self.beta2 ** self.t)
            return params - self.lr * v_hat / (np.sqrt(s_hat) + self.eps)
        raise ValueError(self.name)


class Model:
    name = "base"
    task = "regression"

    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.n, self.d = X.shape
        self._init_params()

    def _init_params(self):
        raise NotImplementedError

    def predict(self, X=None):
        raise NotImplementedError

    def loss_and_grad(self):
        raise NotImplementedError

    def get_params(self):
        raise NotImplementedError

    def set_params(self, params):
        raise NotImplementedError

    def param_dim(self):
        raise NotImplementedError

    def plot_line(self, ax, X_orig):
        pass


class LinearRegression(Model):
    name = "Linear Regression"
    task = "regression"

    def _init_params(self):
        self.w = np.zeros((self.d, 1))
        self.b = 0.0

    def predict(self, X=None):
        X = self.X if X is None else X
        return X @ self.w + self.b

    def loss_and_grad(self):
        y_pred = self.predict()
        error = y_pred - self.y
        loss = float(np.mean(error ** 2))
        grad_w = (2 / self.n) * (self.X.T @ error)
        grad_b = (2 / self.n) * np.sum(error)
        return loss, (grad_w, grad_b)

    def get_params(self):
        return np.concatenate([self.w.flatten(), [self.b]])

    def set_params(self, p):
        self.w = p[:self.d].reshape(-1, 1)
        self.b = p[self.d]

    def param_dim(self):
        return self.d + 1

    def plot_line(self, ax, X_orig):
        if X_orig.shape[1] == 1:
            xs = np.linspace(X_orig.min(), X_orig.max(), 100).reshape(-1, 1)
            ys = xs @ self.w + self.b
            ax.plot(xs.flatten(), ys.flatten(), "r-", linewidth=2, label="model")


class RidgeRegression(Model):
    name = "Ridge Regression"
    task = "regression"

    def __init__(self, X, y, alpha=1.0):
        self.alpha = alpha
        super().__init__(X, y)

    def _init_params(self):
        self.w = np.zeros((self.d, 1))
        self.b = 0.0

    def predict(self, X=None):
        X = self.X if X is None else X
        return X @ self.w + self.b

    def loss_and_grad(self):
        y_pred = self.predict()
        error = y_pred - self.y
        loss = float(np.mean(error ** 2) + self.alpha * np.sum(self.w ** 2))
        grad_w = (2 / self.n) * (self.X.T @ error) + 2 * self.alpha * self.w
        grad_b = (2 / self.n) * np.sum(error)
        return loss, (grad_w, grad_b)

    def get_params(self):
        return np.concatenate([self.w.flatten(), [self.b]])

    def set_params(self, p):
        self.w = p[:self.d].reshape(-1, 1)
        self.b = p[self.d]

    def param_dim(self):
        return self.d + 1

    def plot_line(self, ax, X_orig):
        if X_orig.shape[1] == 1:
            xs = np.linspace(X_orig.min(), X_orig.max(), 100).reshape(-1, 1)
            ys = xs @ self.w + self.b
            ax.plot(xs.flatten(), ys.flatten(), "r-", linewidth=2, label="model")


class PolynomialRegression(Model):
    name = "Polynomial Regression"
    task = "regression"

    def __init__(self, X, y, degree=3):
        self.degree = degree
        self.x_min = float(X[:, 0].min())
        self.x_max = float(X[:, 0].max())
        X_scaled = self._scale(X)
        Xp = self._expand(X_scaled)
        super().__init__(Xp, y)
        self.X_raw = X

    def _scale(self, X):
        x = X[:, 0:1]
        center = (self.x_max + self.x_min) / 2
        half = (self.x_max - self.x_min) / 2 + 1e-12
        return (x - center) / half

    def _expand(self, X_scaled):
        x = X_scaled[:, 0:1]
        cols = [np.ones((len(x), 1))]
        for k in range(1, self.degree + 1):
            cols.append(x ** k)
        return np.hstack(cols)

    def _init_params(self):
        self.w = np.zeros((self.d, 1))

    def predict(self, X=None):
        X = self.X if X is None else X
        return X @ self.w

    def loss_and_grad(self):
        y_pred = self.predict()
        error = y_pred - self.y
        loss = float(np.mean(error ** 2))
        grad_w = (2 / self.n) * (self.X.T @ error)
        return loss, (grad_w,)

    def get_params(self):
        return self.w.flatten().copy()

    def set_params(self, p):
        self.w = p.reshape(-1, 1)

    def param_dim(self):
        return self.d

    def plot_line(self, ax, X_orig):
        if X_orig.shape[1] == 1:
            xs = np.linspace(X_orig.min(), X_orig.max(), 200).reshape(-1, 1)
            Xp = self._expand(self._scale(xs))
            ys = Xp @ self.w
            ax.plot(xs.flatten(), ys.flatten(), "r-", linewidth=2, label="model")


class LogisticRegression(Model):
    name = "Logistic Regression"
    task = "classification"

    def _init_params(self):
        self.w = np.zeros((self.d, 1))
        self.b = 0.0

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def predict(self, X=None):
        X = self.X if X is None else X
        return self._sigmoid(X @ self.w + self.b)

    def loss_and_grad(self):
        p = self.predict()
        eps = 1e-9
        loss = float(-np.mean(self.y * np.log(p + eps) + (1 - self.y) * np.log(1 - p + eps)))
        error = p - self.y
        grad_w = (1 / self.n) * (self.X.T @ error)
        grad_b = (1 / self.n) * np.sum(error)
        return loss, (grad_w, grad_b)

    def get_params(self):
        return np.concatenate([self.w.flatten(), [self.b]])

    def set_params(self, p):
        self.w = p[:self.d].reshape(-1, 1)
        self.b = p[self.d]

    def param_dim(self):
        return self.d + 1

    def plot_line(self, ax, X_orig):
        if X_orig.shape[1] == 1:
            xs = np.linspace(X_orig.min(), X_orig.max(), 200).reshape(-1, 1)
            ys = self._sigmoid(xs @ self.w + self.b)
            ax.plot(xs.flatten(), ys.flatten(), "r-", linewidth=2, label="model")
        elif X_orig.shape[1] == 2:
            w1, w2 = self.w.flatten()
            if abs(w2) > 1e-6:
                xs = np.linspace(X_orig[:, 0].min(), X_orig[:, 0].max(), 100)
                ys = -(w1 * xs + self.b) / w2
                ax.plot(xs, ys, "r-", linewidth=2, label="decision boundary")


class KMeans(Model):
    name = "K-Means"
    task = "clustering"

    def __init__(self, X, y, k=3):
        self.k = k
        super().__init__(X, y)

    def _init_params(self):
        rng = np.random.default_rng(0)
        idx = rng.choice(self.n, self.k, replace=False)
        self.centers = self.X[idx].copy()
        self._assign()

    def _assign(self):
        dists = np.linalg.norm(self.X[:, None, :] - self.centers[None, :, :], axis=2)
        self.labels = dists.argmin(axis=1)

    def predict(self, X=None):
        X = self.X if X is None else X
        dists = np.linalg.norm(X[:, None, :] - self.centers[None, :, :], axis=2)
        return dists.argmin(axis=1)

    def loss_and_grad(self):
        dists_sq = np.sum((self.X[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        loss = float(np.mean(np.min(dists_sq, axis=1)))
        grad = np.zeros_like(self.centers)
        for j in range(self.k):
            mask = self.labels == j
            if mask.any():
                grad[j] = (2 / mask.sum()) * (self.centers[j] - self.X[mask].mean(0))
        return loss, (grad,)

    def get_params(self):
        return self.centers.flatten().copy()

    def set_params(self, p):
        self.centers = p.reshape(self.k, self.d)
        self._assign()

    def param_dim(self):
        return self.k * self.d

    def plot_line(self, ax, X_orig):
        ax.scatter(self.centers[:, 0], self.centers[:, 1],
                   c="red", s=200, marker="X", edgecolors="black",
                   linewidths=2, zorder=10, label="centers")


class MLP(Model):
    name = "Neural Network (MLP)"
    task = "classification"

    def __init__(self, X, y, hidden=8):
        self.hidden = hidden
        rng = np.random.default_rng(0)
        self.W1_init = rng.normal(0, 0.5, (X.shape[1], hidden))
        self.b1_init = np.zeros((1, hidden))
        self.W2_init = rng.normal(0, 0.5, (hidden, 1))
        self.b2_init = np.zeros((1, 1))
        super().__init__(X, y)

    def _init_params(self):
        self.W1 = self.W1_init.copy()
        self.b1 = self.b1_init.copy()
        self.W2 = self.W2_init.copy()
        self.b2 = self.b2_init.copy()

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def _forward(self, X):
        Z1 = X @ self.W1 + self.b1
        A1 = np.tanh(Z1)
        Z2 = A1 @ self.W2 + self.b2
        A2 = self._sigmoid(Z2)
        return A1, A2

    def predict(self, X=None):
        X = self.X if X is None else X
        _, A2 = self._forward(X)
        return A2

    def loss_and_grad(self):
        A1, A2 = self._forward(self.X)
        eps = 1e-9
        loss = float(-np.mean(self.y * np.log(A2 + eps) + (1 - self.y) * np.log(1 - A2 + eps)))
        dZ2 = (A2 - self.y) / self.n
        dW2 = A1.T @ dZ2
        db2 = np.sum(dZ2, axis=0, keepdims=True)
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * (1 - A1 ** 2)
        dW1 = self.X.T @ dZ1
        db1 = np.sum(dZ1, axis=0, keepdims=True)
        return loss, (dW1, db1, dW2, db2)

    def get_params(self):
        return np.concatenate([
            self.W1.flatten(), self.b1.flatten(),
            self.W2.flatten(), self.b2.flatten()
        ])

    def set_params(self, p):
        d = self.X.shape[1]
        h = self.hidden
        i = 0
        self.W1 = p[i:i + d * h].reshape(d, h); i += d * h
        self.b1 = p[i:i + h].reshape(1, h); i += h
        self.W2 = p[i:i + h].reshape(h, 1); i += h
        self.b2 = p[i:i + 1].reshape(1, 1)

    def param_dim(self):
        d = self.X.shape[1]
        h = self.hidden
        return d * h + h + h + 1

    def plot_line(self, ax, X_orig):
        if X_orig.shape[1] == 1:
            xs = np.linspace(X_orig.min(), X_orig.max(), 200).reshape(-1, 1)
            ys = self.predict(xs)
            ax.plot(xs.flatten(), ys.flatten(), "r-", linewidth=2, label="model")
        elif X_orig.shape[1] == 2:
            x1_min, x1_max = X_orig[:, 0].min() - 1, X_orig[:, 0].max() + 1
            x2_min, x2_max = X_orig[:, 1].min() - 1, X_orig[:, 1].max() + 1
            grid_size = 60
            xx, yy = np.meshgrid(
                np.linspace(x1_min, x1_max, grid_size),
                np.linspace(x2_min, x2_max, grid_size)
            )
            grid = np.c_[xx.ravel(), yy.ravel()]
            Z = self.predict(grid).reshape(xx.shape)
            ax.contour(xx, yy, Z, levels=[0.5], colors="red", linewidths=2)


# ============================================================
#               کنترلر سرعت تطبیقی (فوق‌سریع)
# ============================================================

class AdaptiveSpeedController:
    """
    سرعت تطبیقی چند-مرحله‌ای:
      - تغییر بزرگ: delay نزدیک max_ms (آروم، قابل دیدن)
      - تغییر متوسط: delay متوسط
      - تغییر خیلی کوچک: delay به min_ms می‌رسه و حتی از اون کمتر
        (مثلاً 0.05ms) — عملاً در حد پیکوثانیه
    """

    def __init__(self, min_ms=0.05, max_ms=200.0, ema_alpha=0.3,
                 scale_power=0.5, min_delay_floor=0.05):
        self.min_ms = float(min_ms)
        self.max_ms = float(max_ms)
        self.ema_alpha = ema_alpha
        self.scale_power = scale_power
        self.min_delay_floor = float(min_delay_floor)
        self.prev_params = None
        self.ema_change = None
        self.change_history = []
        self.current_delay = self.max_ms

    def reset(self):
        self.prev_params = None
        self.ema_change = None
        self.change_history = []
        self.current_delay = self.max_ms

    def update(self, params):
        if self.prev_params is None:
            change = 0.0
        else:
            change = float(np.linalg.norm(params - self.prev_params))
        self.prev_params = params.copy()

        if self.ema_change is None:
            self.ema_change = change
        else:
            self.ema_change = (self.ema_alpha * change +
                               (1 - self.ema_alpha) * self.ema_change)
        self.change_history.append(self.ema_change)

        # مقیاس خودکار از میانه‌ی تاریخچه
        if len(self.change_history) > 5:
            k = float(np.median(self.change_history[-50:])) + 1e-12
        else:
            k = 1e-6

        x = max(self.ema_change, 1e-15)
        p = self.scale_power
        ratio = (x ** p) / (x ** p + k ** p + 1e-18)
        # ratio ∈ (0, 1): نزدیک 1 = تغییر بزرگ = کند
        #                 نزدیک 0 = تغییر کوچک = سریع

        # نگاشت غیرخطی: توان 3 روی ratio برای شیب تند در ناحیه‌ی میانی
        # ratio = 0.5 → delay ≈ میانه
        # ratio < 0.1 → delay نزدیک min_ms (فوق سریع)
        ratio_sharp = ratio ** 3

        delay = self.min_ms + (self.max_ms - self.min_ms) * ratio_sharp
        delay = max(self.min_delay_floor, delay)
        self.current_delay = delay
        return delay

    def steps_per_tick(self, delay_ms):
        """
        وقتی delay خیلی کوچک است (مثلاً 0.05ms) و Tk اجازه‌ی
        after(0) نمی‌ده، چند ایپاک در یک تیک پردازش می‌کنیم تا
        عملاً سرعت پیکوثانیه‌ای بشه.
        """
        if delay_ms >= 1.0:
            return 1
        # هر تیک حداقل 1ms هست (محدودیت Tk)، پس به‌جاش چند ایپاک می‌زنیم
        # مثلاً delay=0.05 → 20 ایپاک در هر 1ms
        return max(1, int(round(1.0 / max(delay_ms, 0.01))))


# ============================================================
#                         رابط کاربری
# ============================================================

MODELS = {
    "Linear Regression": LinearRegression,
    "Ridge Regression": RidgeRegression,
    "Polynomial Regression": PolynomialRegression,
    "Logistic Regression": LogisticRegression,
    "K-Means": KMeans,
    "Neural Network (MLP)": MLP,
}


class GradientDescentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Multi-Model Visualizer")
        self.root.geometry("1450x820")

        self.running = False
        self.after_id = None
        self.loss_history = []
        self.preview_only = False  # فقط پیش‌نمایش، بدون آموزش

        # ---------- پنل کنترل ----------
        control = ttk.Frame(root, padding=10)
        control.pack(side=tk.LEFT, fill=tk.Y)
        control.configure(width=340)

        ttk.Label(control, text="⚙ تنظیمات", font=("Arial", 14, "bold")).pack(pady=5)

        ttk.Label(control, text="دیتاست آماده:").pack(anchor="w")
        self.dataset_choice = ttk.Combobox(
            control,
            values=[
                "linear_noisy", "linear_clean", "quadratic", "exponential",
                "sinusoidal", "outliers", "scaled", "random",
                "logistic_1d", "logistic_2d", "blobs", "moons"
            ],
            state="readonly", width=32
        )
        self.dataset_choice.set("linear_noisy")
        self.dataset_choice.pack(pady=2)
        self.dataset_choice.bind("<<ComboboxSelected>>", self._on_dataset_change)

        ttk.Label(control, text="مدل:").pack(anchor="w")
        self.model_choice = ttk.Combobox(
            control, values=list(MODELS.keys()), state="readonly", width=32
        )
        self.model_choice.set("Linear Regression")
        self.model_choice.pack(pady=2)
        self.model_choice.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Label(control, text="X (سطرها با ;، ستون‌ها با ,):").pack(anchor="w")
        self.entry_x = ttk.Entry(control, width=34)
        self.entry_x.pack(pady=2)

        ttk.Label(control, text="y (با کاما):").pack(anchor="w")
        self.entry_y = ttk.Entry(control, width=34)
        self.entry_y.pack(pady=2)

        ttk.Label(control, text="Learning Rate:").pack(anchor="w")
        self.entry_lr = ttk.Entry(control, width=34)
        self.entry_lr.insert(0, "0.01")
        self.entry_lr.pack(pady=2)

        ttk.Label(control, text="Epochs:").pack(anchor="w")
        self.entry_epochs = ttk.Entry(control, width=34)
        self.entry_epochs.insert(0, "2000")
        self.entry_epochs.pack(pady=2)

        ttk.Label(control, text="Optimizer:").pack(anchor="w")
        self.opt_choice = ttk.Combobox(
            control, values=["GD", "Momentum", "RMSProp", "Adam"],
            state="readonly", width=32
        )
        self.opt_choice.set("GD")
        self.opt_choice.pack(pady=2)

        ttk.Label(control, text="Polynomial degree / K-Means k / MLP hidden:").pack(anchor="w")
        self.entry_special = ttk.Entry(control, width=34)
        self.entry_special.insert(0, "3")
        self.entry_special.pack(pady=2)

        ttk.Label(control, text="Ridge alpha:").pack(anchor="w")
        self.entry_alpha = ttk.Entry(control, width=34)
        self.entry_alpha.insert(0, "1.0")
        self.entry_alpha.pack(pady=2)

        ttk.Separator(control).pack(fill="x", pady=6)

        self.var_adaptive = tk.BooleanVar(value=True)
        ttk.Checkbutton(control, text="سرعت تطبیقی (Dynamic)",
                        variable=self.var_adaptive).pack(anchor="w")

        ttk.Label(control, text="حداقل ms / حداکثر ms:").pack(anchor="w")
        frame_ms = ttk.Frame(control)
        frame_ms.pack(fill="x")
        self.entry_min_ms = ttk.Entry(frame_ms, width=10)
        self.entry_min_ms.insert(0, "0.05")   # ← حالا اعشاری
        self.entry_min_ms.pack(side=tk.LEFT)
        self.entry_max_ms = ttk.Entry(frame_ms, width=10)
        self.entry_max_ms.insert(0, "200")
        self.entry_max_ms.pack(side=tk.LEFT, padx=4)

        ttk.Label(control, text="سرعت ثابت (ms):").pack(anchor="w")
        self.speed_var = tk.IntVar(value=30)
        self.speed_scale = ttk.Scale(
            control, from_=1, to=200, orient="horizontal",
            variable=self.speed_var, command=self._on_speed_change
        )
        self.speed_scale.pack(fill="x", pady=2)
        self.lbl_speed = ttk.Label(control, text="30 ms")
        self.lbl_speed.pack(anchor="w")

        ttk.Separator(control).pack(fill="x", pady=6)

        self.btn_start = ttk.Button(control, text="▶ شروع", command=self.start)
        self.btn_start.pack(fill="x", pady=2)
        self.btn_pause = ttk.Button(control, text="⏸ توقف", command=self.pause, state="disabled")
        self.btn_pause.pack(fill="x", pady=2)
        self.btn_reset = ttk.Button(control, text="⟲ ریست", command=self.reset)
        self.btn_reset.pack(fill="x", pady=2)
        self.btn_save = ttk.Button(control, text="💾 ذخیره (JSON)", command=self.save_result)
        self.btn_save.pack(fill="x", pady=2)

        ttk.Separator(control).pack(fill="x", pady=6)

        self.lbl_info = ttk.Label(control, text="", justify="left",
                                  font=("Consolas", 9), foreground="#0a3d62")
        self.lbl_info.pack(anchor="w")

        # ---------- نمودارها ----------
        self.fig, (self.ax_data, self.ax_loss) = plt.subplots(1, 2, figsize=(12, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- بارگذاری اولیه + پیش‌نمایش ---
        self._load_dataset()
        self._preview_data()

    # ---------- رویدادها ----------
    def _on_dataset_change(self, event=None):
        self._load_dataset()
        self._preview_data()

    def _on_model_change(self, event=None):
        self._preview_data()

    def _load_dataset(self, event=None):
        kind = self.dataset_choice.get()
        try:
            X, y, _ = make_dataset(kind, n=50, seed=42)
        except Exception:
            return
        Xs, ys = to_csv_strings(X, y)
        self.entry_x.delete(0, tk.END)
        self.entry_x.insert(0, Xs)
        self.entry_y.delete(0, tk.END)
        self.entry_y.insert(0, ys)

    def _preview_data(self):
        """
        فقط داده‌ها رو روی نمودار نشون می‌ده — بدون ساخت مدل یا آموزش.
        به محض تغییر دیتاست یا مدل صدا زده می‌شه.
        """
        if self.running:
            return  # وسط آموزش نپریم

        try:
            X = parse_X(self.entry_x.get())
            y = parse_y(self.entry_y.get())
        except Exception:
            return

        if X.shape[0] != y.shape[0] or X.shape[0] == 0:
            return

        # حدس نوع task از اسم مدل
        model_name = self.model_choice.get()
        cls = MODELS.get(model_name)
        task = getattr(cls, "task", "regression") if cls else "regression"

        self.ax_data.clear()
        self.ax_loss.clear()

        if task == "clustering" and X.shape[1] >= 2:
            self.ax_data.scatter(X[:, 0], X[:, 1], c="blue", s=30, alpha=0.6)
        elif X.shape[1] == 1:
            if task == "classification":
                self.ax_data.scatter(X.flatten(), y.flatten(),
                                     c=y.flatten(), cmap="coolwarm", s=40)
            else:
                self.ax_data.scatter(X.flatten(), y.flatten(), c="blue", s=40)
        elif X.shape[1] == 2:
            if task == "classification":
                self.ax_data.scatter(X[:, 0], X[:, 1], c=y.flatten(),
                                     cmap="coolwarm", s=40)
            else:
                self.ax_data.scatter(X[:, 0], X[:, 1], c="blue", s=40)

        self.ax_data.set_xlabel("X₁" if X.shape[1] >= 1 else "X")
        self.ax_data.set_ylabel(
            "y" if X.shape[1] == 1 and task != "clustering"
            else "X₂" if X.shape[1] == 2 else ""
        )
        self.ax_data.set_title(f"پیش‌نمایش داده — {model_name}")
        self.ax_data.grid(True, alpha=0.3)

        self.ax_loss.set_title("Learning Curve")
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.grid(True, alpha=0.3)
        self.ax_loss.text(0.5, 0.5, "دکمه شروع را بزنید",
                          ha="center", va="center", alpha=0.5,
                          transform=self.ax_loss.transAxes)

        self.canvas.draw_idle()
        self.lbl_info.config(text=f"پیش‌نمایش: {X.shape[0]} نقطه، {X.shape[1]} ویژگی")

    def _on_speed_change(self, val):
        v = int(float(val))
        self.speed_var.set(v)
        self.lbl_speed.config(text=f"{v} ms")

    def _build_model(self, X, y):
        name = self.model_choice.get()
        cls = MODELS[name]
        special = self.entry_special.get().strip()
        alpha = float(self.entry_alpha.get())

        if cls is PolynomialRegression:
            return cls(X, y, degree=int(special))
        if cls is KMeans:
            return cls(X, y, k=int(special))
        if cls is MLP:
            return cls(X, y, hidden=int(special))
        if cls is RidgeRegression:
            return cls(X, y, alpha=alpha)
        return cls(X, y)

    # ---------- شروع ----------
    def start(self):
        try:
            X = parse_X(self.entry_x.get())
            y = parse_y(self.entry_y.get())
            lr = float(self.entry_lr.get())
            epochs = int(self.entry_epochs.get())
            min_ms = float(self.entry_min_ms.get())
            max_ms = float(self.entry_max_ms.get())
        except Exception as e:
            messagebox.showerror("خطا", f"ورودی‌ها نامعتبر:\n{e}")
            return

        if X.shape[0] != y.shape[0]:
            messagebox.showerror("خطا", "تعداد X و y برابر نیست!")
            return

        if min_ms >= max_ms:
            messagebox.showerror("خطا", "min_ms < max_ms لازمه!")
            return

        try:
            self.model = self._build_model(X, y)
        except Exception as e:
            messagebox.showerror("خطا", f"ساخت مدل ناموفق:\n{e}")
            return

        self.X_orig, self.y_orig = X, y
        self.epochs = epochs
        self.current_epoch = 0
        self.loss_history = []

        pdim = self.model.param_dim()
        self.optimizer = Optimizer(
            name=self.opt_choice.get(),
            shape=(pdim,),
            lr=lr,
        )
        self.params = self.model.get_params()

        self.speed_controller = AdaptiveSpeedController(
            min_ms=min_ms, max_ms=max_ms, ema_alpha=0.3,
            scale_power=0.5, min_delay_floor=min_ms
        )
        self.speed_controller.reset()

        self.ax_data.clear()
        self.ax_loss.clear()

        self.loss_line, = self.ax_loss.plot([], [], "g-", linewidth=2)
        self.ax_loss.set_xlabel("Epoch")
        self.ax_loss.set_ylabel("Loss")
        self.ax_loss.set_title("Learning Curve")
        self.ax_loss.grid(True, alpha=0.3)

        self.running = True
        self.btn_start.config(state="disabled")
        self.btn_pause.config(state="normal")
        self.update_frame()

    # ---------- حلقه‌ی آموزش (multi-step per tick) ----------
    def update_frame(self):
        if not self.running or self.current_epoch >= self.epochs:
            self._finish()
            return

        # تعداد ایپاک‌های پردازش‌شده در این تیک
        delay_guess = getattr(self.speed_controller, "current_delay", 30.0)
        if self.var_adaptive.get():
            n_steps = self.speed_controller.steps_per_tick(delay_guess)
        else:
            n_steps = 1

        # حداکثر steps برای جلوگیری از فریز شدن UI
        n_steps = min(n_steps, 200)

        loss = None
        explosion = False

        for _ in range(n_steps):
            if self.current_epoch >= self.epochs:
                break

            loss, grads = self.model.loss_and_grad()
            grad_vec = np.concatenate([g.flatten() for g in grads])

            grad_norm = float(np.linalg.norm(grad_vec))
            if grad_norm > 100.0:
                grad_vec = grad_vec * (100.0 / (grad_norm + 1e-12))

            self.params = self.optimizer.step(self.params, grad_vec)
            self.model.set_params(self.params)

            self.current_epoch += 1
            self.loss_history.append(loss)

            if (not np.isfinite(loss)) or loss > 1e12:
                explosion = True
                break

        if explosion:
            self.running = False
            self.lbl_info.config(
                text=f"⚠ انفجار گرادیان در ایپاک {self.current_epoch}!\n"
                     f"Loss = {fmt(loss)}\n"
                     f"LR رو کم کن یا degree رو کمتر کن."
            )
            self.btn_start.config(state="normal", text="▶ ادامه")
            self.btn_pause.config(state="disabled")
            self.canvas.draw_idle()
            return

        # --- به‌روزرسانی نمودار داده ---
        self.ax_data.clear()
        X, y = self.X_orig, self.y_orig

        if self.model.task == "clustering":
            labels = self.model.predict(X)
            self.ax_data.scatter(X[:, 0], X[:, 1], c=labels,
                                 cmap="viridis", s=30, alpha=0.6)
        elif X.shape[1] == 1:
            self.ax_data.scatter(X.flatten(), y.flatten(),
                                 c=y.flatten() if self.model.task == "classification" else "blue",
                                 cmap="coolwarm" if self.model.task == "classification" else None,
                                 s=40)
        elif X.shape[1] == 2:
            self.ax_data.scatter(X[:, 0], X[:, 1],
                                 c=y.flatten() if self.model.task == "classification" else "blue",
                                 cmap="coolwarm" if self.model.task == "classification" else None,
                                 s=40)

        self.ax_data.grid(True, alpha=0.3)
        self.model.plot_line(self.ax_data, X)

        if X.shape[1] == 1 and self.model.task == "regression":
            y_pred = self.model.predict()
            y_all = np.concatenate([y.flatten(), y_pred.flatten()])
            y_all = y_all[np.isfinite(y_all)]
            if y_all.size > 0:
                lo, hi = np.min(y_all), np.max(y_all)
                pad = (hi - lo) * 0.1 + 1e-6
                self.ax_data.set_ylim(lo - pad, hi + pad)

        self.ax_data.set_title(
            f"{self.model.name} - Epoch {self.current_epoch}/{self.epochs}"
        )

        # --- به‌روزرسانی نمودار Loss ---
        self.loss_line.set_data(np.arange(1, len(self.loss_history) + 1),
                                self.loss_history)
        finite_losses = [l for l in self.loss_history if np.isfinite(l)]
        if finite_losses:
            max_l = max(finite_losses)
            if max_l > 1e6:
                self.ax_loss.set_ylim(0, 1e6)
            else:
                self.ax_loss.relim()
                self.ax_loss.autoscale_view()
        self.ax_loss.set_title("Learning Curve")

        # --- سرعت ---
        if self.var_adaptive.get():
            delay = self.speed_controller.update(self.params)
            mode = "تطبیقی"
        else:
            delay = max(1, self.speed_var.get())
            mode = "ثابت"

        # Tk بعد از 0 مجاز نیست → حداقل 1ms واقعی
        tk_delay = max(1, int(round(delay)))

        self.lbl_info.config(
            text=f"مدل: {self.model.name}\n"
                 f"Epoch: {self.current_epoch}/{self.epochs}\n"
                 f"Loss: {fmt(loss) if loss is not None else '-'}\n"
                 f"LR: {fmt(self.optimizer.lr)}\n"
                 f"Optimizer: {self.optimizer.name}\n"
                 f"سرعت: {delay:.2f} ms ({mode}) × {n_steps} step/tick\n"
                 f"تغییر: {fmt(self.speed_controller.ema_change)}\n"
                 f"پارامترها: {self.params.size}"
        )

        self.canvas.draw_idle()
        self.after_id = self.root.after(tk_delay, self.update_frame)

    def _finish(self):
        self.running = False
        self.btn_start.config(state="normal", text="▶ ادامه")
        self.btn_pause.config(state="disabled")
        self.canvas.draw_idle()

    def pause(self):
        self.running = False
        if self.after_id:
            self.root.after_cancel(self.after_id)
        self.btn_start.config(state="normal", text="▶ ادامه")
        self.btn_pause.config(state="disabled")

    def reset(self):
        self.pause()
        self.current_epoch = 0
        self.loss_history = []
        if hasattr(self, "speed_controller"):
            self.speed_controller.reset()
        self._preview_data()
        self.lbl_info.config(text="")
        self.btn_start.config(text="▶ شروع")

    def save_result(self):
        if not hasattr(self, "model"):
            messagebox.showwarning("هشدار", "اول یه بار اجرا کن!")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json")],
            title="ذخیره نتیجه"
        )
        if not path:
            return
        data = {
            "model": self.model.name,
            "optimizer": self.optimizer.name,
            "lr": self.optimizer.lr,
            "epochs": self.epochs,
            "final_loss": self.loss_history[-1] if self.loss_history else None,
            "loss_history": self.loss_history,
            "params": self.params.tolist(),
            "X": self.X_orig.tolist(),
            "y": self.y_orig.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        messagebox.showinfo("موفق", f"ذخیره شد:\n{path}")


if __name__ == "__main__":
    root = tk.Tk()
    app = GradientDescentGUI(root)
    root.mainloop()