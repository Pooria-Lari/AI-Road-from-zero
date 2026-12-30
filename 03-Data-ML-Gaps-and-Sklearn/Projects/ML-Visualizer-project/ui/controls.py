import tkinter as tk
from tkinter import ttk
from data.datasets import NAMES as DATASETS
from models import MODELS
from preprocessing.transforms import SCALERS
from preprocessing.pipeline import MISSING, OUTLIERS, PCA
from training.optimizers import NAMES as OPTIMIZERS

FIELDS = [
    ("dataset", "Dataset", "linear_noisy", DATASETS),
    ("x", "X (; rows, , cols)", "", None),
    ("y", "y", "", None),
    ("missing", "Missing values", "Mean", MISSING),
    ("outliers", "Outlier removal", "None", OUTLIERS),
    ("scaler", "Scaling", "Standard", SCALERS),
    ("pca", "PCA components", "None", PCA),
    ("test_size", "Test size", "0.2", None),
    ("backend", "Backend", "Manual", ["Manual", "scikit-learn"]),
    ("model", "Model", "Linear Regression", list(MODELS)),
    ("preset", "Preset", "Balanced", ["Simple", "Balanced", "Complex"]),
    ("optimizer", "Optimizer", "GD", OPTIMIZERS),
    ("lr", "Learning rate", "0.01", None),
    ("epochs", "Epochs", "2000", None),
    ("special", "Degree/k/depth/trees x10", "3", None),
    ("alpha", "Ridge alpha / SVM C", "1.0", None),
    ("min_ms", "Min delay (ms)", "0.05", None),
    ("max_ms", "Max delay (ms)", "200", None),
    ("fixed_ms", "Fixed delay (ms)", "30", None),
]


def build(parent):
    grid = ttk.Frame(parent)
    grid.pack(fill="x")
    v = {}
    for row, (key, label, default, choices) in enumerate(FIELDS):
        ttk.Label(grid, text=label).grid(row=row, column=0, sticky="w")
        v[key] = tk.StringVar(value=default)
        if choices:
            w = ttk.Combobox(grid, textvariable=v[key], values=choices,
                             state="readonly", width=20)
        else:
            w = ttk.Entry(grid, textvariable=v[key], width=22)
        w.grid(row=row, column=1, pady=1)
        v[key + "_widget"] = w
    v["adaptive"] = tk.BooleanVar(value=True)
    ttk.Checkbutton(parent, text="Adaptive speed", variable=v["adaptive"]).pack(anchor="w")
    return v
