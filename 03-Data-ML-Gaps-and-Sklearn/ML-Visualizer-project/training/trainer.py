import numpy as np
from .optimizers import Optimizer


class Trainer:
    def __init__(self, model, optimizer_name, lr, epochs):
        self.model, self.epochs = model, epochs
        self.opt = Optimizer(optimizer_name, model.vector().size, lr)
        self.history, self.clipped, self.diverged = [], 0, False

    @property
    def epoch(self):
        return len(self.history)

    @property
    def done(self):
        limit = 1 if getattr(self.model, 'one_shot', False) else self.epochs
        return self.diverged or self.epoch >= limit

    def run(self, steps):
        for _ in range(steps):
            if self.done:
                break
            loss, grads = self.model.loss_and_grad()
            g = np.concatenate([x.ravel() for x in grads])
            norm = np.linalg.norm(g)
            if norm > 100:
                g, self.clipped = g * 100 / norm, self.clipped + 1
            self.model.load(self.opt.step(self.model.vector(), g))
            self.history.append(loss)
            self.diverged = not np.isfinite(loss) or loss > 1e12
