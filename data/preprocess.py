import pandas as pd
import numpy as np

class DataPreprocessor:
    def run(self, df, fill_method="ffill", handle_outliers=True, outlier_std=5.0):
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["stock", "date"]).reset_index(drop=True)
        num_cols = df.select_dtypes(include=[np.number]).columns
        for col in num_cols:
            if fill_method == "ffill":
                df[col] = df.groupby("stock")[col].transform(lambda x: x.ffill().bfill())
                df[col] = df[col].fillna(0)
            elif fill_method == "zero":
                df[col] = df[col].fillna(0)
        if handle_outliers:
            for col in num_cols:
                if col in ["date", "stock", "open", "high", "low", "close"]:
                    continue
                df[col] = df.groupby("date")[col].transform(self._winsorize, outlier_std)
        df["ret_1d"] = df.groupby("stock")["close"].pct_change()
        if "market_cap" in df.columns:
            df["log_mcap"] = np.log(df["market_cap"] + 1)
        if "volume" in df.columns:
            df["volume_ma5"] = df.groupby("stock")["volume"].rolling(5).mean().reset_index(0,drop=True)
        return df

    def _winsorize(self, series, n=5.0):
        median = series.median()
        mad = (series - median).abs().median()
        if mad == 0:
            return series
        upper = median + n * mad * 1.4826
        lower = median - n * mad * 1.4826
        return series.clip(lower, upper)