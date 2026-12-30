import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from models import toolkit as M
from models.toolkit import (PCA, SimpleImputer, permutation_importance, train_test_split,
                            cross_val_score, make_pipeline, StandardScaler,
                            MinMaxScaler, RobustScaler)
from time import perf_counter
from models import backend
from models.backend import models

from models.metrics import get_scores
from ui.metrics_view import show as show_metrics

SCALERS = {"Standard": StandardScaler, "MinMax": MinMaxScaler, "Robust": RobustScaler}


class Lab(tk.Toplevel):
    def __init__(self, parent, X, y, names, settings):
        super().__init__(parent)
        self.title("Model Lab")
        self.geometry("1200x750")
        y = y.ravel()
        keep = ~np.isnan(y)
        if settings["missing"] == "Drop rows":
            keep &= ~np.isnan(X).any(1)
        self.X, self.y, self.settings = X[keep], y[keep], settings
        self.names = names or [f"x{i + 1}" for i in range(X.shape[1])]
        self.results, self.fitted = [], {}

        top = ttk.Frame(self, padding=6)
        top.pack(fill="x")
        values = np.unique(self.y)
        guess = "classification" if len(values) <= 10 and np.all(values % 1 == 0) else "regression"
        ttk.Label(top, text="Task").pack(side="left")
        self.task = tk.StringVar(value=guess)
        ttk.Combobox(top, textvariable=self.task, state="readonly", width=15,
                     values=["classification", "regression"]).pack(side="left", padx=4)
        ttk.Button(top, text="Run all models", command=self.run).pack(side="left")
        ttk.Button(top, text="Export results", command=self.export).pack(side="left", padx=4)
        ttk.Button(top, text="All metrics", command=self.all_metrics).pack(side="left")
        self.advice = ttk.Label(self, padding=6, font=("Arial", 11, "bold"))
        self.advice.pack(anchor="w")
        self.table = ttk.Treeview(self, show="headings", height=9)
        self.table.pack(fill="x", padx=6)
        self.table.bind("<<TreeviewSelect>>", lambda e: self.show())

        row = ttk.Frame(self, padding=6)
        row.pack(fill="x")
        ttk.Label(row, text=f"Predict ({', '.join(self.names)[:80]}):").pack(side="left")
        self.sample = ttk.Entry(row, width=45)
        self.sample.pack(side="left", padx=4)
        ttk.Button(row, text="Predict", command=self.predict).pack(side="left")
        self.answer = ttk.Label(row, font=("Arial", 11, "bold"))
        self.answer.pack(side="left", padx=8)

        fig = Figure(figsize=(11, 3.8), layout="constrained")
        self.ax1, self.ax2 = fig.subplots(1, 2)
        self.canvas = FigureCanvasTkAgg(fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def pipeline(self, model):
        s = self.settings
        steps = [SimpleImputer(strategy="median" if s["missing"] == "Median" else "mean")]
        if s["scaler"] in SCALERS:
            steps.append(SCALERS[s["scaler"]]())
        if s["pca"] != "None":
            steps.append(PCA(int(s["pca"])))
        return make_pipeline(*steps, model)

    def run(self):
        self.advice.config(text="Running...")
        self.update_idletasks()
        try:
            self.evaluate()
        except ValueError as e:
            self.advice.config(text="")
            messagebox.showerror("Error", str(e), parent=self)

    def evaluate(self):
        task = self.task.get()
        classify = task == "classification"
        size = float(self.settings["test_size"]) or 0.2
        Xtr, Xte, ytr, yte = train_test_split(
            self.X, self.y, test_size=size, random_state=42,
            stratify=self.y if classify else None)
        smallest = np.unique(ytr, return_counts=True)[1].min() if classify else len(ytr) // 2
        folds = int(min(5, smallest))
        if folds < 2:
            raise ValueError("Not enough samples per class for cross-validation")
        scoring = "f1_macro" if classify else "r2"
        results, self.fitted = [], {}
        for name, model in models(task, min(5, len(ytr) // 2)).items():
            pipe = self.pipeline(model)
            began = perf_counter()
            cv = cross_val_score(pipe, Xtr, ytr, cv=folds, scoring=scoring)
            pred = pipe.fit(Xtr, ytr).predict(Xte)
            row = {"Model": name, f"CV {scoring}": cv.mean(), "CV std": cv.std()}
            if classify:
                row.update({
                    "Accuracy": M.accuracy_score(yte, pred),
                    "Precision": M.precision_score(yte, pred, average="macro", zero_division=0),
                    "Recall": M.recall_score(yte, pred, average="macro", zero_division=0),
                    "F1": M.f1_score(yte, pred, average="macro", zero_division=0)})
            else:
                row.update({"R2": M.r2_score(yte, pred),
                            "MAE": M.mean_absolute_error(yte, pred),
                            "RMSE": M.mean_squared_error(yte, pred) ** 0.5})
            row["Time (s)"] = perf_counter() - began
            results.append(row)
            self.fitted[name] = (pipe, pred)
        self.results = sorted(results, key=lambda r: r[f"CV {scoring}"], reverse=True)
        self.Xte, self.yte, self.done_task = Xte, yte, task

        columns = list(self.results[0])
        self.table["columns"] = columns
        for c in columns:
            self.table.heading(c, text=c)
            self.table.column(c, width=130)
        self.table.delete(*self.table.get_children())
        for r in self.results:
            self.table.insert("", "end", iid=r["Model"], values=[
                v if isinstance(v, str) else f"{v:.3f}" for v in r.values()])
        best = self.results[0]
        base = next(r for r in results if r["Model"] == "Baseline")
        text = f"[{backend.current}] Recommended: {best['Model']}  (CV {scoring} = {best[f'CV {scoring}']:.3f})"
        if best[f"CV {scoring}"] - base[f"CV {scoring}"] < 0.05:
            text += "  |  Warning: barely better than the baseline"
        self.advice.config(text=text)
        self.table.selection_set(best["Model"])

    def show(self):
        if not self.table.selection():
            return
        name = self.table.selection()[0]
        pipe, pred = self.fitted[name]
        self.ax1.clear()
        self.ax2.clear()
        if self.done_task == "classification":
            labels = np.unique(self.y)
            cm = M.confusion_matrix(self.yte, pred, labels=labels)
            self.ax1.imshow(cm, cmap="Blues")
            for (i, j), v in np.ndenumerate(cm):
                self.ax1.text(j, i, v, ha="center", va="center",
                              color="white" if v > cm.max() / 2 else "black")
            ticks = [f"{v:g}" for v in labels]
            self.ax1.set_xticks(range(len(labels)), ticks)
            self.ax1.set_yticks(range(len(labels)), ticks)
            self.ax1.set(title=f"Confusion matrix: {name}", xlabel="Predicted", ylabel="Actual")
        else:
            self.ax1.scatter(self.yte, pred)
            lims = [self.yte.min(), self.yte.max()]
            self.ax1.plot(lims, lims, "r--")
            self.ax1.set(title=f"Actual vs predicted: {name}",
                         xlabel="Actual", ylabel="Predicted")
        imp = permutation_importance(pipe, self.Xte, self.yte, n_repeats=5,
                                     random_state=0).importances_mean
        top = np.argsort(imp)[-10:]
        self.ax2.barh([self.names[i] for i in top], imp[top])
        self.ax2.set_title("Feature importance (permutation, test set)")
        self.canvas.draw_idle()

    def predict(self):
        try:
            if not self.table.selection():
                raise ValueError("Run the models and select one first")
            row = [float(v) for v in self.sample.get().split(",")]
            if len(row) != self.X.shape[1]:
                raise ValueError(f"Enter {self.X.shape[1]} comma separated values")
            pipe = self.fitted[self.table.selection()[0]][0]
            self.answer.config(text=f"Result: {pipe.predict([row])[0]:.4g}")
        except ValueError as e:
            messagebox.showerror("Error", str(e), parent=self)

    def all_metrics(self):
        if not self.table.selection():
            messagebox.showwarning("Warning", "Run the models first", parent=self)
            return
        name = self.table.selection()[0]
        pipe, pred = self.fitted[name]
        Z = self.Xte
        for step in pipe.steps:
            Z = step.transform(Z)
        extra = {}
        if self.done_task == "classification":
            m = pipe.model
            scores, proba = get_scores(m, Z)
            extra = {"scores": scores, "probabilities": proba,
                     "classes": getattr(m, "classes_", getattr(m, "classes", None))}
        show_metrics(self, f"{name} (test set)", self.done_task, Z, self.yte, pred, **extra)

    def export(self):
        if not self.results:
            return
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv")
        if path:
            pd.DataFrame(self.results).to_csv(path, index=False)
