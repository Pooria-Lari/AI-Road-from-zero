import json
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from data.datasets import make, to_text
from data.loader import parse, read_csv, build_xy
from models import MODELS
from preprocessing.pipeline import Pipeline
from training.trainer import Trainer
from training.speed import AdaptiveSpeed
from models.metrics import get_scores
from ui.metrics_view import show as show_metrics
from . import controls, plots
from .presets import PRESETS
from .recommend import Recommender
from .playground import Playground
from models import backend
from .cleaner import Cleaner
from .lab import Lab
import pandas as pd

SETTINGS = ("x", "y", "missing", "outliers", "scaler", "pca", "test_size",
            "model", "backend", "optimizer", "lr", "special", "alpha")


class App:
    def __init__(self, root):
        self.root = root
        root.title("Multi-Model Visualizer")
        root.geometry("1400x850")
        panel = ttk.Frame(root, padding=10)
        panel.pack(side=tk.LEFT, fill=tk.Y)
        self.v = controls.build(panel)
        for key in ("model", "preset"):
            self.v[key].trace_add("write", self.apply_preset)
        self.v["backend"].trace_add("write", lambda *_: setattr(
            backend, "current", self.v["backend"].get()))
        for text, cmd in [("Load CSV", self.load_csv), ("Start / Resume", self.start),
                          ("Pause", self.pause), ("Reset", self.reset),
                          ("Save (JSON)", self.save),
                          ("Model Lab", self.open_lab),
                          ("Playground", lambda: Playground(self.root)),
                          ("Auto Recommend", self.recommend),
                          ("All Metrics", self.show_metrics)]:
            ttk.Button(panel, text=text, command=cmd).pack(fill="x")
        self.info = ttk.Label(panel, font=("Consolas", 9))
        self.info.pack(anchor="w")
        fig = Figure(figsize=(11, 5), layout="constrained")
        self.ax, self.ax_loss = fig.subplots(1, 2)
        self.canvas = FigureCanvasTkAgg(fig, master=root)
        self.canvas.get_tk_widget().pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.after_id = self.trainer = self.signature = None
        self.v["dataset_widget"].bind("<<ComboboxSelected>>", lambda e: self.load())
        self.v["model_widget"].bind("<<ComboboxSelected>>", lambda e: self.reset())
        self.load()

    def load(self):
        for key, text in zip("xy", to_text(*make(self.v["dataset"].get()))):
            self.v[key].set(text)
        self.reset()

    def load_csv(self):
        path = filedialog.askopenfilename(filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            Cleaner(self.root, path, self.use_frame)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def use_frame(self, df, target):
        columns = [["" if pd.isna(v) else str(v) for v in df[c]] for c in df.columns]
        x, y = build_xy(list(df.columns), columns, target)
        self.names = [c for c in df.columns if c != target]
        self.v["x"].set(x)
        self.v["y"].set(y)
        self.v["dataset"].set("CSV file")
        self.reset()

    def open_lab(self):
        try:
            X, y = parse(self.v["x"].get(), self.v["y"].get())
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        names = getattr(self, "names", [])
        if self.v["dataset"].get() != "CSV file" or len(names) != X.shape[1]:
            names = None
        settings = {k: self.v[k].get() for k in ("missing", "scaler", "pca", "test_size")}
        Lab(self.root, X, y, names, settings)

    def apply_preset(self, *_):
        preset = PRESETS.get(self.v["model"].get(), {}).get(self.v["preset"].get(), {})
        for key, value in preset.items():
            self.v[key].set(str(value))

    def recommend(self):
        try:
            X, y = parse(self.v["x"].get(), self.v["y"].get())
        except ValueError as e:
            messagebox.showerror("Error", str(e))
            return
        Recommender(self, X, y)

    def show_metrics(self):
        if self.trainer is None:
            messagebox.showwarning("Warning", "Train a model first")
            return
        model, (X, y) = self.trainer.model, self.pipe.test
        part = "test set"
        if not len(X):
            (X, y), part = self.pipe.train, "train set"
        Z, y = self.pipe.transform(X), y.ravel()
        raw = model.predict(Z)
        pred, extra = raw.ravel(), {}
        if model.task == "classification":
            if getattr(model, "one_shot", False):
                m = model.model
                scores, proba = get_scores(m, Z)
                classes = getattr(m, "classes_", getattr(m, "classes", None))
            else:
                scores, proba, classes = np.c_[1 - pred, pred], True, np.array([0.0, 1.0])
                pred = (pred >= 0.5).astype(float)
            extra = {"scores": scores, "probabilities": proba, "classes": classes}
        show_metrics(self.root, f"{self.v['model'].get()} ({part})", model.task, Z, y,
                     pred, **extra)

    def reset(self):
        self.pause()
        self.trainer = None
        self.info.config(text="")
        try:
            X, y = parse(self.v["x"].get(), self.v["y"].get())
        except ValueError as e:
            self.info.config(text=str(e))
            return
        plots.draw(self.ax, self.ax_loss, X, y, title="Raw data preview")
        self.canvas.draw_idle()

    def pause(self):
        if self.after_id:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def start(self):
        self.pause()
        get = lambda k: self.v[k].get().strip()
        try:
            signature = [get(k) for k in SETTINGS]
            epochs = int(get("epochs"))
            old = self.trainer
            finished = old is not None and (old.diverged or old.epoch >= epochs)
            if old is None or finished or signature != self.signature:
                X, y = parse(get("x"), get("y"))
                pipe = Pipeline(X, y, get("missing"), get("outliers"), get("scaler"),
                                get("pca"), float(get("test_size")))
                Xtr, ytr = pipe.train
                model = MODELS[get("model")](pipe.transform(Xtr), ytr,
                                             int(get("special")), float(get("alpha")))
                self.trainer = Trainer(model, get("optimizer"), float(get("lr")), epochs)
                self.pipe, self.speed, self.signature = pipe, AdaptiveSpeed(), signature
            self.trainer.epochs = epochs
            self.tick()
        except (ValueError, IndexError) as e:
            messagebox.showerror("Error", str(e))

    def score(self, X, y):
        if not len(X):
            return "-"
        model, Z = self.trainer.model, self.pipe.transform(X)
        if model.task == "clustering":
            return f"inertia {model.distances(Z).min(1).mean():.4g}"
        p = model.predict(Z)
        if model.task == "classification":
            return f"accuracy {np.mean((p >= 0.5) == y):.1%}"
        return f"MSE {np.mean((p - y) ** 2):.4g}"

    def tick(self):
        t = self.trainer
        adaptive = self.v["adaptive"].get()
        t.run(self.speed.steps() if adaptive else 1)
        if adaptive:
            delay = self.speed.update(t.model.vector(), float(self.v["min_ms"].get()),
                                      float(self.v["max_ms"].get()))
        else:
            delay = float(self.v["fixed_ms"].get())
        (X, y), (Xt, yt) = self.pipe.train, self.pipe.test
        plots.draw(self.ax, self.ax_loss, X, y, t.model, self.pipe, t.history,
                   f"{self.v['model'].get()} - epoch {t.epoch}/{t.epochs}")
        if len(Xt) and X.shape[1] <= 2:
            second = yt[:, 0] if X.shape[1] == 1 else Xt[:, 1]
            self.ax.scatter(Xt[:, 0], second, marker="s", facecolors="none",
                            edgecolors="black", label="test")
            self.ax.legend()
        self.canvas.draw_idle()
        warning = "\nDiverged: lower the learning rate" if t.diverged else ""
        self.info.config(text=f"Train: {self.score(X, y)}\nTest: {self.score(Xt, yt)}\n"
                              f"Outliers removed: {self.pipe.removed}\n"
                              f"Delay: {delay:.2f} ms{warning}")
        self.after_id = None if t.done else self.root.after(max(1, round(delay)), self.tick)

    def save(self):
        t = self.trainer
        if t is None:
            messagebox.showwarning("Warning", "Run a training first")
            return
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if not path:
            return
        pipe, comp = self.pipe, self.pipe.components
        data = {"settings": dict(zip(SETTINGS[2:], self.signature[2:])),
                "epochs": t.epoch, "loss_history": t.history,
                "params": t.model.vector().tolist(), "fill": pipe.fill.tolist(),
                "center": pipe.scaler.center.tolist(), "scale": pipe.scaler.scale.tolist(),
                "components": None if comp is None else comp.tolist(),
                "pca_mean": None if comp is None else pipe.mean.tolist(),
                "X": self.v["x"].get(), "y": self.v["y"].get()}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
