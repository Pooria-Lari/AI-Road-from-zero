import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from data.datasets import make
from models.scratch import KNN, Tree, SVM
from models.toolkit import Pipe, cross_val_score
from training.optimizers import Optimizer, NAMES


class GammaSVM(SVM):
    g = 1.0

    def kernel(self, A, B):
        d = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
        return np.exp(-self.g * np.maximum(d, 0)) + 1


def figure(parent, columns):
    fig = Figure(figsize=(11, 5.5), layout="constrained")
    axes = fig.subplots(1, columns)
    canvas = FigureCanvasTkAgg(fig, master=parent)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return axes, canvas


class Playground(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title("Playground")
        self.geometry("1150x720")
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True)
        live, race = ttk.Frame(tabs), ttk.Frame(tabs)
        tabs.add(live, text="Live models")
        tabs.add(race, text="Optimizer race")
        self.job = self.race_job = None
        self.build_live(live)
        self.build_race(race)

    # ---------- live models ----------
    def build_live(self, frame):
        bar = ttk.Frame(frame, padding=6)
        bar.pack(fill="x")
        self.kind = tk.StringVar(value="KNN")
        self.data = tk.StringVar(value="moons")
        for var, values in [(self.kind, ["KNN", "Decision Tree", "SVM"]),
                            (self.data, ["moons", "logistic_2d", "empty"])]:
            box = ttk.Combobox(bar, textvariable=var, values=values,
                               state="readonly", width=14)
            box.pack(side="left", padx=4)
        box.bind("<<ComboboxSelected>>", lambda e: self.load())
        self.sliders = {}
        for name, lo, hi, start in [("k", 1, 30, 5), ("depth", 1, 6, 3),
                                    ("log10 C", -2, 3, 1), ("log10 gamma", -2, 2, 0)]:
            s = tk.Scale(bar, label=name, from_=lo, to=hi, orient="horizontal", length=130,
                         resolution=0.1 if "log" in name else 1)
            s.set(start)
            s.config(command=lambda _: self.schedule())
            s.pack(side="left", padx=4)
            self.sliders[name] = s
        self.kind.trace_add("write", lambda *_: self.schedule())
        ttk.Label(frame, text="Left click: add blue point    Right click: add red point").pack()
        (self.ax, self.side), self.canvas = figure(frame, 2)
        self.canvas.mpl_connect("button_press_event", self.click)
        self.load()

    def load(self):
        if self.data.get() == "empty":
            self.X, self.y = np.empty((0, 2)), np.empty(0)
        else:
            self.X, self.y = make(self.data.get(), n=80)
        self.schedule()

    def click(self, event):
        if event.inaxes is not self.ax or event.button not in (1, 3):
            return
        self.X = np.vstack([self.X, [event.xdata, event.ydata]])
        self.y = np.append(self.y, float(event.button == 3))
        self.schedule()

    def schedule(self):
        """Refit once after the user stops moving a slider."""
        if not hasattr(self, "canvas"):
            return
        if self.job:
            self.after_cancel(self.job)
        self.job = self.after(150, self.refit)

    def refit(self):
        self.job = None
        self.ax.clear()
        self.side.clear()
        self.side.axis("off")
        X, y, kind = self.X, self.y, self.kind.get()
        counts = [int((y == c).sum()) for c in (0, 1)]
        lo = X.min(0) - 0.5 if len(X) else np.array([-3.0, -3.0])
        hi = X.max(0) + 0.5 if len(X) else np.array([3.0, 3.0])
        title = "Add points of both colors"
        if min(counts):
            value = {n: s.get() for n, s in self.sliders.items()}
            if kind == "KNN":
                model = KNN(True, k=int(value["k"]))
            elif kind == "Decision Tree":
                model = Tree(True, max_depth=int(value["depth"]))
            else:
                model = GammaSVM(True, C=10 ** value["log10 C"], g=10 ** value["log10 gamma"])
            model.fit(X, y)
            gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 90), np.linspace(lo[1], hi[1], 90))
            z = model.predict(np.c_[gx.ravel(), gy.ravel()]).reshape(gx.shape)
            self.ax.contourf(gx, gy, z, levels=[-0.5, 0.5, 1.5], cmap="coolwarm", alpha=0.25)
            title = f"{kind} | train accuracy {np.mean(model.predict(X) == y):.0%}"
            if min(counts) >= 5:
                cv = cross_val_score(Pipe(model), X, y, 5, "f1_macro").mean()
                title += f" | CV F1 {cv:.2f}"
            if kind == "Decision Tree":
                self.draw_tree(model.root, 0.0, 1.0, 0)
                self.side.set(xlim=(0, 1), ylim=(-7, 0.5), title="Tree")
            elif kind == "SVM":
                sv = model.X[(np.abs(model.beta) > 1e-6).any(0)]
                self.ax.scatter(sv[:, 0], sv[:, 1], s=130, facecolors="none",
                                edgecolors="black")
                self.side.text(0.1, 0.5, f"{len(sv)} support vectors (circled)")
        self.ax.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", vmin=0, vmax=1)
        self.ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), title=title)
        self.canvas.draw_idle()

    def draw_tree(self, node, left, right, depth):
        x = (left + right) / 2
        if isinstance(node, tuple):
            text = f"x{node[0] + 1}<={node[1]:.2f}"
            for child, a, b in [(node[2], left, x), (node[3], x, right)]:
                self.side.plot([x, (a + b) / 2], [-depth, -depth - 1], "gray", lw=0.8)
                self.draw_tree(child, a, b, depth + 1)
            color = "white"
        else:
            text = str(int(node.argmax()))
            color = "#f4a582" if node.argmax() else "#92c5de"
        self.side.text(x, -depth, text, ha="center", va="center",
                       fontsize=max(5, 10 - depth), bbox=dict(boxstyle="round", fc=color))

    # ---------- optimizer race ----------
    def build_race(self, frame):
        bar = ttk.Frame(frame, padding=6)
        bar.pack(fill="x")
        ttk.Label(bar, text="Learning rate").pack(side="left")
        self.lr = tk.StringVar(value="0.05")
        ttk.Entry(bar, textvariable=self.lr, width=8).pack(side="left", padx=4)
        ttk.Button(bar, text="Start race", command=self.start_race).pack(side="left")
        (self.surface, self.curves), self.race_canvas = figure(frame, 2)

    def start_race(self):
        try:
            lr = float(self.lr.get())
        except ValueError:
            return
        if self.race_job:
            self.after_cancel(self.race_job)
        x, y = make("linear_noisy")
        x, y = x[:, 0], (y - y.mean()) / y.std()
        x = (x - x.mean()) / x.std() + 1.5  # offset gives an elongated loss surface
        self.A, self.t = np.c_[x, np.ones_like(x)], y
        w, b = np.meshgrid(np.linspace(-2.5, 3.5, 100), np.linspace(-4, 3, 100))
        loss = ((w[..., None] * x + b[..., None] - y) ** 2).mean(-1)
        self.surface.clear()
        self.curves.clear()
        self.surface.contour(w, b, loss, levels=np.geomspace(loss.min() + 0.01, loss.max(), 20))
        self.surface.set(title="Loss surface", xlabel="w", ylabel="b")
        self.curves.set(title="Loss", xlabel="Step", yscale="log")
        self.runners = []
        for name, color in zip(NAMES, ["red", "blue", "green", "black"]):
            path, losses = [np.array([-2.0, 2.0])], []
            line, = self.surface.plot([], [], color=color, label=name, lw=1.5)
            curve, = self.curves.plot([], [], color=color, label=name)
            self.runners.append((Optimizer(name, 2, lr), path, losses, line, curve))
        self.surface.legend()
        self.race_step(0)

    def race_step(self, step):
        for opt, path, losses, line, curve in self.runners:
            error = self.A @ path[-1] - self.t
            loss = np.mean(error**2)
            if loss < 1e6:  # a diverged runner stops
                losses.append(loss)
                path.append(opt.step(path[-1], 2 / len(self.t) * self.A.T @ error))
            line.set_data(*np.array(path).T)
            curve.set_data(np.arange(len(losses)), losses)
        self.curves.relim()
        self.curves.autoscale_view()
        self.race_canvas.draw_idle()
        if step < 200:
            self.race_job = self.after(30, self.race_step, step + 1)
