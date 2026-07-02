import pandas as pd
import numpy as np

class PerformanceMetrics:
    @staticmethod
    def calculate(equity_curve, rf=0.02, n_tests=20):
        rets = equity_curve.pct_change().dropna()
        total_ret = (equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
        years = len(rets) / 252
        ann_ret = (1 + total_ret) ** (1 / years) - 1 if years > 0 else 0
        ann_vol = rets.std() * np.sqrt(252)
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0
        dd = (equity_curve / equity_curve.cummax() - 1).min()
        deflated_sharpe = sharpe / np.sqrt(1 + np.log(n_tests))
        return {
            "总收益": f"{total_ret*100:.2f}%",
            "年化收益": f"{ann_ret*100:.2f}%",
            "年化波动": f"{ann_vol*100:.2f}%",
            "夏普比率": f"{sharpe:.2f}",
            "Deflated Sharpe": f"{deflated_sharpe:.2f}",
            "最大回撤": f"{dd*100:.2f}%"
        }