import numpy as np

class PortfolioOptimizer:
    def __init__(self, max_weight=0.1, max_turnover=0.2, allow_short=False):
        self.max_weight = max_weight
        self.max_turnover = max_turnover
        self.allow_short = allow_short

    def optimize(self, scores, cov_matrix=None, prev_weights=None):
        n = len(scores)
        w_raw = np.exp(scores - scores.mean())
        w_raw = w_raw / w_raw.sum()

        if prev_weights is not None:
            target = w_raw
            turnover = np.sum(np.abs(target - prev_weights))
            if turnover > self.max_turnover:
                alpha = self.max_turnover / turnover
                w_raw = prev_weights * (1 - alpha) + target * alpha
                w_raw = w_raw / np.sum(np.abs(w_raw))

        w_raw = np.clip(w_raw, -self.max_weight if self.allow_short else 0, self.max_weight)
        w = w_raw / np.sum(np.abs(w_raw))
        return w