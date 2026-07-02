import numpy as np

class TurnoverConstrainedOptimizer:
    def __init__(self, max_turnover=0.3):
        self.max_turnover = max_turnover

    def allocate(self, scores, prev_weights=None):
        w = np.exp(scores - scores.mean())
        w = w / w.sum()
        if prev_weights is not None:
            turnover = np.abs(w - prev_weights).sum()
            if turnover > self.max_turnover:
                w = 0.7 * prev_weights + 0.3 * w
                w = w / w.sum()
        return w