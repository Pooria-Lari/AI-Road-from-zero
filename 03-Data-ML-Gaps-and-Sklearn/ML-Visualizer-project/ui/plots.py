import numpy as np


def draw(ax, ax_loss, X, y, model=None, scaler=None, history=(), title=""):
    ax.clear()
    ax_loss.clear()
    d, t = X.shape[1], y.ravel()
    task = model.task if model else None
    if d == 1:
        ax.scatter(X[:, 0], t, c=t if task == "classification" else "tab:blue", cmap="coolwarm")
        if model:
            xs = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
            ax.plot(xs[:, 0], model.predict(scaler.transform(xs)).ravel(), "r", lw=2)
    else:
        colors = t
        if task == "clustering":
            colors = model.predict(scaler.transform(X))
        if d == 2 and task in ("classification", "clustering"):
            gx, gy = np.meshgrid(*[np.linspace(X[:, i].min() - 1, X[:, i].max() + 1, 80)
                                   for i in (0, 1)])
            z = model.predict(scaler.transform(np.c_[gx.ravel(), gy.ravel()])).reshape(gx.shape)
            clustering = task == "clustering"
            levels = np.arange(model.special + 1) - 0.5 if clustering else np.linspace(0, 1, 11)
            ax.contourf(gx, gy, z, levels=levels, alpha=0.25,
                        cmap="viridis" if clustering else "coolwarm")
        ax.scatter(X[:, 0], X[:, 1], c=colors,
                   cmap="viridis" if task == "clustering" else "coolwarm")
        if task == "clustering":
            c = scaler.inverse(model.params[0])
            ax.scatter(c[:, 0], c[:, 1], c="red", s=200, marker="X", edgecolors="black")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax_loss.plot(np.arange(1, len(history) + 1), history, "g", lw=2,
                 marker="o" if len(history) == 1 else None)
    ax_loss.set(title="Learning Curve", xlabel="Epoch", ylabel="Loss")
    ax_loss.grid(alpha=0.3)
