import numpy as np

class RiskAwareGating:
    def __init__(self):
        self.returns = []           # 策略日收益率序列
        self.model_ic = {}          # 各模型近期IC

    def update_returns(self, daily_ret):
        self.returns.append(daily_ret)
        if len(self.returns) > 60:
            self.returns.pop(0)

    def update_ic(self, model_name, ic):
        if model_name not in self.model_ic:
            self.model_ic[model_name] = []
        self.model_ic[model_name].append(ic)
        if len(self.model_ic[model_name]) > 20:
            self.model_ic[model_name].pop(0)

    def get_risk_scale(self, model_name, current_ic):
        # 稳定性因子
        if model_name in self.model_ic and len(self.model_ic[model_name]) > 5:
            past_ic_std = np.std(self.model_ic[model_name])
            stability = 1.0 / (1.0 + past_ic_std * 10)
        else:
            stability = 0.5

        # 回撤因子
        if len(self.returns) >= 20:
            rets = np.array(self.returns[-20:])
            peak = np.maximum.accumulate(rets)
            drawdown = np.min((rets - peak) / (peak + 1e-8))
            dd_factor = np.exp(drawdown)
        else:
            dd_factor = 1.0

        # 波动因子
        if len(self.returns) >= 20:
            vol = np.std(self.returns[-20:])
            vol_factor = 1.0 / (1.0 + vol * 50)
        else:
            vol_factor = 1.0

        scale = current_ic * stability * dd_factor * vol_factor
        return max(0.0, min(scale, 2.0))