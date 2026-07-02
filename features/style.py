import pandas as pd
import numpy as np

def market_beta_neutralize(df, factor_cols, mkt_ret_col="mkt_ret"):
    df = df.copy()
    for col in factor_cols:
        if mkt_ret_col not in df.columns:
            continue
        def _neutralize(group):
            x = group[mkt_ret_col].values.astype(float)
            y = group[col].values.astype(float)
            valid = ~np.isnan(x) & ~np.isnan(y)
            if valid.sum() < 10:
                return y
            x, y = x[valid], y[valid]
            x = x - x.mean()
            y = y - y.mean()
            beta = (x @ y) / (x @ x + 1e-8)
            return y - beta * x
        df[col] = df.groupby("date").apply(
            lambda g: pd.Series(_neutralize(g), index=g.index)
        ).reset_index(0, drop=True)
    return df