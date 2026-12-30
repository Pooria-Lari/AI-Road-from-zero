import csv
import numpy as np

MISSING = {"", "na", "n/a", "nan", "null", "?"}


def parse(x_text, y_text):
    """NaN is allowed here; the pipeline handles it."""
    X = np.array([[float(v) for v in r.split(",")] for r in x_text.strip().split(";")])
    y = np.array([float(v) for v in y_text.split(",")]).reshape(-1, 1)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of rows")
    if np.isinf(X).any() or np.isinf(y).any():
        raise ValueError("Data contains infinity")
    return X, y


def encode(values):
    """Numeric column stays numeric; text column is one-hot encoded."""
    clean = [None if v.strip().lower() in MISSING else v.strip() for v in values]
    try:
        return [np.array([np.nan if v is None else float(v) for v in clean])]
    except ValueError:
        cats = sorted({v for v in clean if v is not None})
        if len(cats) > 20:
            raise ValueError("A text column has more than 20 categories; remove it first")
        chosen = cats[1:] if len(cats) == 2 else cats
        return [np.array([np.nan if v is None else float(v == c) for v in clean])
                for c in chosen]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    if len(rows) < 3 or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("CSV needs a header, at least 2 rows and equal row lengths")
    return rows[0], list(zip(*rows[1:]))


def build_xy(header, columns, target):
    t = header.index(target)
    y = encode(columns[t])
    if len(y) != 1:
        raise ValueError("Target must be numeric or have exactly 2 classes")
    features = [c for i, col in enumerate(columns) if i != t for c in encode(col)]
    X = np.column_stack(features)
    to_x = ";".join(",".join(f"{v:.10g}" for v in r) for r in X)
    return to_x, ",".join(f"{v:.10g}" for v in y[0])
