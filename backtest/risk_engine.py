import numpy as np

class RiskEngine:
    def __init__(self, max_leverage=1.0, max_drawdown=0.2):
        self.max_leverage = max_leverage
        self.max_drawdown = max_drawdown

    def clip_weights(self, weights):
        weights = np.clip(weights, -0.1, 0.1)
        net_leverage = np.sum(np.abs(weights))
        if net_leverage > self.max_leverage:
            weights = weights / net_leverage * self.max_leverage
        return weights

    def volatility_scaling(self, weights, returns_window):
        vol = np.std(returns_window) if len(returns_window) > 5 else 0.01
        scale = 1.0 / (1.0 + vol * 10)
        return weights * scale