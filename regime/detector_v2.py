import pandas as pd
import numpy as np

class RegimeDetectorV2:
    def __init__(self):
        self.vol_mean = None
        self.vol_std = None
        self.ret_mean = None
        self.ret_std = None

    def fit(self, df):
        daily = df.groupby("date")["ret_1d"].agg(["mean", "std"])
        self.vol_mean = daily["std"].mean()
        self.vol_std = daily["std"].std()
        self.ret_mean = daily["mean"].mean()
        self.ret_std = daily["mean"].std()
        return self

    def transform(self, df):
        daily_vol = df.groupby("date")["ret_1d"].std()
        daily_ret = df.groupby("date")["ret_1d"].mean()
        vol_z = (daily_vol - self.vol_mean) / (self.vol_std + 1e-8)
        trend = daily_ret.rolling(5).mean()
        regime = pd.DataFrame({"vol_regime": vol_z, "trend_regime": trend}).reset_index()
        regime.columns = ["date", "vol_regime", "trend_regime"]
        return df.merge(regime, on="date", how="left")