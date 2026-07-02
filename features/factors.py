import pandas as pd
import numpy as np
from typing import List

class FactorGenerator:
    def __init__(self, windows: List[int] = [5, 10, 20, 60]):
        self.windows = windows

    def generate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        print("生成因子...")
        df = df.copy()
        df = self._momentum(df)
        df = self._ma(df)
        df = self._volume(df)
        df = self._volatility(df)
        df = self._technical(df)
        df = self._valuation(df)
        df = self._size(df)
        return df

    def _factor_cols(self, df):
        base = [
            "date", "stock", "open", "high", "low", "close", "volume", "amount",
            "future_ret", "label",
            "industry", "industry_id", "stock_id", "mcap_bucket"
        ]
        return [c for c in df.columns if c not in base]

    def _momentum(self, df):
        for w in self.windows:
            # 价格动量
            df[f"mom_{w}"] = df.groupby("stock")["close"].pct_change(w)
            # 经波动率调整的动量
            ret = df.groupby("stock")["close"].pct_change()
            vol = ret.groupby(df["stock"]).rolling(w).std().reset_index(0, drop=True)
            df[f"mom_adj_{w}"] = df[f"mom_{w}"] / (vol + 1e-8)
            # 短期反转
            if w <= 10:
                df[f"rev_{w}"] = -df[f"mom_{w}"]
        return df

    def _ma(self, df):
        for w in self.windows:
            ma = df.groupby("stock")["close"].rolling(w).mean().reset_index(0,drop=True)
            df[f"ma_bias_{w}"] = df["close"] / (ma+1e-8) - 1
        return df

    def _volume(self, df):
        for w in self.windows:
            df[f"vol_chg_{w}"] = df.groupby("stock")["volume"].pct_change(w)
            vol_ma = df.groupby("stock")["volume"].rolling(w).mean().reset_index(0,drop=True)
            df[f"vol_ratio_{w}"] = df["volume"] / (vol_ma+1e-8)
        return df

    def _volatility(self, df):
        ret = df.groupby("stock")["close"].pct_change()
        for w in self.windows:
            df[f"vol_{w}"] = ret.groupby(df["stock"]).rolling(w).std().reset_index(0,drop=True)
        return df

    def _technical(self, df):
        delta = df.groupby("stock")["close"].diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        for w in [14,28]:
            avg_gain = gain.groupby(df["stock"]).rolling(w).mean().reset_index(0,drop=True)
            avg_loss = loss.groupby(df["stock"]).rolling(w).mean().reset_index(0,drop=True)
            rs = avg_gain / (avg_loss+1e-8)
            df[f"rsi_{w}"] = 100 - 100/(1+rs)
        return df

    def _valuation(self, df):
        for col in ["pe","pb","ps"]:
            if col in df.columns:
                df[f"factor_{col}"] = df[col]
                df[f"ep_{col}"] = 1/(df[col]+1e-8)
        return df

    def _size(self, df):
        if "market_cap" in df.columns:
            df["log_mcap"] = np.log(df["market_cap"]+1)
            df["size_rank"] = df.groupby("date")["market_cap"].rank(pct=True)
        return df