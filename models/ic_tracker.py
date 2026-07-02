import numpy as np

class ICTracker:
    def __init__(self, window=10, temperature=2.0, prior=0.0):
        self.window = window
        self.temperature = temperature
        self.prior = prior
        self.ic_history = {}

    def update(self, name, ic):
        self.ic_history.setdefault(name, []).append(ic)
        if len(self.ic_history[name]) > self.window:
            self.ic_history[name] = self.ic_history[name][-self.window:]

    def get_weights(self):
        if not self.ic_history:
            return {}
        names = list(self.ic_history.keys())
        scores = []
        for n in names:
            hist = np.array(self.ic_history[n])
            if len(hist) < 3:
                scores.append(0.0)
                continue
            mean = hist.mean()
            std = hist.std() + 1e-8
            shrink = len(hist) / (len(hist) + self.window)
            score = shrink * (mean / std) + (1 - shrink) * self.prior
            scores.append(score)

        scores = np.array(scores)
        scores = np.tanh(scores / self.temperature)
        e = np.exp(scores - scores.max())
        w = e / e.sum()
        return dict(zip(names, w))