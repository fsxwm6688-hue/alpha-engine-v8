import numpy as np

class ICGating:
    def __init__(self, temperature=2.0):
        self.temperature = temperature
        self.ic = {}

    def update(self, name, ic_val):
        self.ic[name] = ic_val

    def weights(self, vol_regime=0.0):
        T = self.temperature * (1 + abs(vol_regime) * 0.5)
        if not self.ic:
            return {}
        names = list(self.ic.keys())
        scores = np.array([self.ic[n] for n in names])
        scores = np.tanh(scores)               # 稳定化
        scores = scores / T
        e = np.exp(scores - scores.max())
        w = e / e.sum()
        return dict(zip(names, w))