import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import pandas as pd

is_num = pd.api.types.is_numeric_dtype


class Cleaner(tk.Toplevel):
    def __init__(self, parent, path, on_done):
        super().__init__(parent)
        self.title("Data Cleaner")
        self.geometry("1200x700")
        self.original = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
        self.original.columns = [str(c) for c in self.original.columns]
        self.df, self.history, self.on_done = self.original.copy(), [], on_done

        left = ttk.Frame(self, padding=8)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Columns (select one or more)").pack(anchor="w")
        self.cols = tk.Listbox(left, selectmode="extended", width=48, height=14,
                               exportselection=False)
        self.cols.pack()
        buttons = ttk.Frame(left)
        buttons.pack(fill="x", pady=6)
        actions = [
            ("Drop columns", self.drop_cols), ("Rename", self.rename),
            ("Drop missing rows", self.drop_na), ("Drop duplicates", self.drop_dup),
            ("Fill: mean", lambda: self.fill("mean")),
            ("Fill: median", lambda: self.fill("median")),
            ("Fill: mode", lambda: self.fill("mode")),
            ("Fill: value", lambda: self.fill("value")),
            ("To numeric", self.to_numeric), ("Replace value", self.replace),
            ("Label encode", self.label), ("One-hot encode", self.one_hot),
            ("Remove outliers", self.outliers), ("Filter rows", self.filter),
            ("Describe", self.describe), ("Undo", self.undo),
            ("Reset all", self.reset), ("Export CSV", self.export),
        ]
        for i, (text, cmd) in enumerate(actions):
            ttk.Button(buttons, text=text, command=cmd).grid(
                row=i // 2, column=i % 2, sticky="ew", padx=1, pady=1)
        buttons.columnconfigure((0, 1), weight=1)
        ttk.Label(left, text="Target column").pack(anchor="w")
        self.target = ttk.Combobox(left, state="readonly")
        self.target.pack(fill="x")
        ttk.Button(left, text="Use for training", command=self.finish).pack(fill="x", pady=6)

        right = ttk.Frame(self)
        right.pack(side="right", fill="both", expand=True)
        self.status = ttk.Label(right)
        self.status.pack(anchor="w")
        box = ttk.Frame(right)
        box.pack(fill="both", expand=True)
        self.table = ttk.Treeview(box, show="headings")
        sy = ttk.Scrollbar(box, orient="vertical", command=self.table.yview)
        sx = ttk.Scrollbar(box, orient="horizontal", command=self.table.xview)
        self.table.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
        sy.pack(side="right", fill="y")
        sx.pack(side="bottom", fill="x")
        self.table.pack(fill="both", expand=True)
        self.refresh()

    def refresh(self):
        df = self.df
        self.cols.delete(0, "end")
        for c in df.columns:
            self.cols.insert("end", f"{c}  [{df[c].dtype}]  missing={df[c].isna().sum()}"
                                    f"  unique={df[c].nunique()}")
        self.table.delete(*self.table.get_children())
        ids = [str(i) for i in range(len(df.columns))]
        self.table["columns"] = ids
        for i, c in zip(ids, df.columns):
            self.table.heading(i, text=c)
            self.table.column(i, width=110, stretch=False)
        for row in df.head(200).itertuples(index=False):
            self.table.insert("", "end", values=["" if pd.isna(v) else str(v) for v in row])
        self.status.config(text=f"{len(df)} rows x {len(df.columns)} columns (showing 200 max)")
        names = list(df.columns)
        self.target["values"] = names
        if self.target.get() not in names and names:
            self.target.set(names[-1])

    def selected(self):
        names = [self.df.columns[i] for i in self.cols.curselection()]
        if not names:
            raise ValueError("Select at least one column")
        return names

    def apply(self, func):
        try:
            new = func(self.df.copy())
            if new is None:
                return
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=self)
            return
        self.history = self.history[-19:] + [self.df]
        self.df = new.reset_index(drop=True)
        self.refresh()

    def ask(self, prompt):
        return simpledialog.askstring("Input", prompt, parent=self)

    def drop_cols(self):
        self.apply(lambda d: d.drop(columns=self.selected()))

    def rename(self):
        def run(d):
            old = self.selected()[0]
            new = self.ask(f"New name for {old}")
            return d.rename(columns={old: new}) if new else None
        self.apply(run)

    def drop_na(self):
        picked = [self.df.columns[i] for i in self.cols.curselection()]
        self.apply(lambda d: d.dropna(subset=picked or None))

    def drop_dup(self):
        self.apply(lambda d: d.drop_duplicates())

    def fill(self, how):
        def run(d):
            names = self.selected()
            value = self.ask("Fill with") if how == "value" else None
            if how == "value" and value is None:
                return None
            for c in names:
                if how == "value":
                    v = float(value) if is_num(d[c]) else value
                elif how == "mode":
                    v = d[c].mode().iloc[0]
                else:
                    v = getattr(d[c], how)()
                d[c] = d[c].fillna(v)
            return d
        self.apply(run)

    def to_numeric(self):
        def run(d):
            for c in self.selected():
                text = d[c].astype("string").str.replace(",", "").str.strip()
                d[c] = pd.to_numeric(text, errors="coerce").astype("float64")
            return d
        self.apply(run)

    def replace(self):
        def run(d):
            names = self.selected()
            old = self.ask("Find (exact cell value)")
            new = None if old is None else self.ask("Replace with (empty = missing)")
            if new is None:
                return None
            for c in names:
                cast = float if is_num(d[c]) else str
                d[c] = d[c].mask(d[c] == cast(old), cast(new) if new else pd.NA)
            return d
        self.apply(run)

    def label(self):
        def run(d):
            for c in self.selected():
                codes = pd.Series(pd.factorize(d[c], sort=True)[0], index=d.index)
                d[c] = codes.where(codes >= 0)
            return d
        self.apply(run)

    def one_hot(self):
        def run(d):
            names = self.selected()
            if any(d[c].nunique() > 20 for c in names):
                raise ValueError("Too many categories (more than 20)")
            return pd.get_dummies(d, columns=names, dtype=int)
        self.apply(run)

    def outliers(self):
        def run(d):
            keep = pd.Series(True, index=d.index)
            for c in self.selected():
                q1, q3 = d[c].quantile([0.25, 0.75])
                margin = 1.5 * (q3 - q1)
                keep &= d[c].between(q1 - margin, q3 + margin) | d[c].isna()
            return d[keep]
        self.apply(run)

    def filter(self):
        def run(d):
            expr = self.ask("Keep rows where, e.g.  age > 10 and city == 'Tehran'")
            return d.query(expr) if expr else None
        self.apply(run)

    def describe(self):
        win = tk.Toplevel(self)
        win.title("Describe")
        text = tk.Text(win, wrap="none", width=110, height=18)
        text.insert("1.0", self.df.describe(include="all").to_string())
        text.pack(fill="both", expand=True)

    def undo(self):
        if self.history:
            self.df = self.history.pop()
            self.refresh()

    def reset(self):
        self.apply(lambda d: self.original.copy())

    def export(self):
        path = filedialog.asksaveasfilename(parent=self, defaultextension=".csv")
        if path:
            self.df.to_csv(path, index=False, encoding="utf-8-sig")

    def finish(self):
        df = self.df
        if len(df) > 5000:
            df = df.sample(5000, random_state=42)
            messagebox.showinfo("Sampled", "Using 5000 random rows for training", parent=self)
        try:
            self.on_done(df, self.target.get())
        except ValueError as e:
            messagebox.showerror("Error", str(e), parent=self)
            return
        self.destroy()
