import numpy as np

class PortfolioOptimizer:
    def __init__(self, method="score_vol"):
        self.method = method

    def allocate(self, scores, volatilities=None):
        if self.method == "equal":
            return np.ones_like(scores) / len(scores)
        elif self.method == "score_vol" and volatilities is not None:
            raw = scores / (volatilities + 1e-6)
            raw = np.exp(raw - raw.mean())
            return raw / raw.sum()
        else:
            raw = np.exp(scores - scores.mean())
            return raw / raw.sum()