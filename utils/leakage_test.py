import pandas as pd
import numpy as np

def check_forward_leakage(df, feature_cols, date_col="date"):
    df = df.sort_values(date_col)
    for col in feature_cols:
        corr_list = []
        grouped = df.groupby(date_col)
        prev = None
        for date, g in grouped:
            if prev is not None and col in g.columns and col in prev.columns:
                corr = g[col].corr(prev[col])
                if not np.isnan(corr):
                    corr_list.append(corr)
            prev = g
        if len(corr_list) > 0:
            mean_corr = np.nanmean(corr_list)
            if abs(mean_corr) > 0.8:
                print(f"[LEAKAGE WARNING] {col}: cross-day mean corr = {mean_corr:.3f}")