import numpy as np

NAMES = ["GD", "Momentum", "RMSProp", "Adam"]


class Optimizer:
    def __init__(self, name, size, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.name, self.lr, self.b1, self.b2, self.eps = name, lr, b1, b2, eps
        self.v, self.s, self.t = np.zeros(size), np.zeros(size), 0

    def step(self, p, g):
        self.t += 1
        if self.name == "GD":
            return p - self.lr * g
        if self.name == "Momentum":
            self.v = self.b1 * self.v + self.lr * g
            return p - self.v
        self.s = self.b2 * self.s + (1 - self.b2) * g**2
        if self.name == "RMSProp":
            return p - self.lr * g / (np.sqrt(self.s) + self.eps)
        self.v = self.b1 * self.v + (1 - self.b1) * g
        v = self.v / (1 - self.b1**self.t)
        s = self.s / (1 - self.b2**self.t)
        return p - self.lr * v / (np.sqrt(s) + self.eps)
