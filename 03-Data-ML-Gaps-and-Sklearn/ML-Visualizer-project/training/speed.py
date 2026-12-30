import numpy as np


class AdaptiveSpeed:
    """Large parameter changes are shown slowly, small ones quickly."""

    def __init__(self):
        self.prev, self.ema, self.history, self.delay = None, None, [], None

    def update(self, params, lo, hi):
        change = 0.0 if self.prev is None else float(np.linalg.norm(params - self.prev))
        self.prev = params.copy()
        self.ema = change if self.ema is None else 0.3 * change + 0.7 * self.ema
        self.history.append(self.ema)
        k = np.median(self.history[-50:]) + 1e-12 if len(self.history) > 5 else 1e-6
        x = max(self.ema, 1e-15) ** 0.5
        self.delay = lo + (hi - lo) * (x / (x + k**0.5)) ** 3
        return self.delay

    def steps(self):
        if self.delay is None or self.delay >= 1:
            return 1
        return min(200, max(1, round(1 / max(self.delay, 0.01))))
