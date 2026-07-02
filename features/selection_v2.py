import numpy as np
import pandas as pd

def rank_ic(df, factor, label):
    tmp = df[[factor, label]].dropna()
    if len(tmp) < 10:
        return np.nan
    return tmp[factor].rank().corr(tmp[label].rank())

class DynamicICSelector:
    def __init__(self, window=60, top_k=30, alpha=0.1):
        self.window = window
        self.top_k = top_k
        self.alpha = alpha
        self.ic_ewma = {}

    def select(self, df, factor_cols, label_col, date_col):
        dates = sorted(df[date_col].unique())
        recent_dates = dates[-self.window:]
        new_ic = {}
        for col in factor_cols:
            ic_list = []
            for d in recent_dates:
                g = df[df[date_col] == d]
                ic = rank_ic(g, col, label_col)
                if not np.isnan(ic):
                    ic_list.append(ic)
            if ic_list:
                new_ic[col] = np.mean(ic_list)
        # 更新 EWMA
        for col, val in new_ic.items():
            if col in self.ic_ewma:
                self.ic_ewma[col] = self.alpha * val + (1 - self.alpha) * self.ic_ewma[col]
            else:
                self.ic_ewma[col] = val
        if not self.ic_ewma:
            return factor_cols[:self.top_k]
        sorted_factors = sorted(self.ic_ewma.items(), key=lambda x: abs(x[1]), reverse=True)
        selected = [f for f, _ in sorted_factors[:self.top_k]]
        return selected