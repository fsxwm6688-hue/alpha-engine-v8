import numpy as np

class RegimeSwitch:
    def __init__(self, window=20):
        self.window = window
        self.state = "unknown"

    def detect(self, rets, vols):
        if len(rets) < 5:
            return "unknown"
        vol = np.std(rets[-self.window:]) if len(rets) >= self.window else np.std(rets)
        trend = np.mean(rets[-10:]) if len(rets) >= 10 else np.mean(rets)
        if vol > 0.03:
            self.state = "crash" if trend < -0.005 else "high_vol_trend"
        elif vol < 0.01:
            self.state = "low_vol_trend"
        else:
            self.state = "mean_reversion" if abs(trend) < 0.005 else "low_vol_trend"
        return self.state