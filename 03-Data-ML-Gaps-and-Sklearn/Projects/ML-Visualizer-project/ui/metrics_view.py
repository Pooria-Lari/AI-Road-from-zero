import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from models import metrics


def show(parent, title, task, X, y, pred, scores=None, probabilities=False, classes=None):
    win = tk.Toplevel(parent)
    win.title(f"Metrics - {title}")
    win.geometry("1200x600")
    per, lines = [], {}
    if task == "classification":
        rows, per, lines = metrics.classification(y, pred, scores, probabilities, classes)
    elif task == "regression":
        rows = metrics.regression(y, pred, X.shape[1])
    else:
        rows = metrics.clustering(X, pred)
    text = tk.Text(win, width=46, font=("Consolas", 10))
    text.pack(side="left", fill="y")
    text.insert("1.0", "\n".join([title, ""] + [f"{k:<36}{v:.4g}" for k, v in rows.items()] + per))
    text.config(state="disabled")
    if task == "clustering":
        return
    fig = Figure(layout="constrained")
    a, b = fig.subplots(1, 2)
    if task == "classification":
        for name, (fpr, tpr, precision, auc, ap) in lines.items():
            a.plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")
            b.step(np.r_[0, tpr[1:]], np.r_[precision[:1], precision], label=f"{name} AP={ap:.3f}")
        a.plot([0, 1], [0, 1], "k--", lw=0.8)
        a.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate")
        b.set(title="Precision-Recall", xlabel="Recall", ylabel="Precision", ylim=(0, 1.05))
        if lines:
            a.legend()
            b.legend()
    else:
        a.scatter(pred, y - pred)
        a.axhline(0, color="r", ls="--")
        a.set(title="Residuals", xlabel="Predicted", ylabel="Actual - predicted")
        b.hist(y - pred, bins=20)
        b.set(title="Residual distribution")
    canvas = FigureCanvasTkAgg(fig, master=win)
    canvas.get_tk_widget().pack(side="right", fill="both", expand=True)
