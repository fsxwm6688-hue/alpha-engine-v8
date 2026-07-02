import pandas as pd
import numpy as np
from config import DATE_COL, STOCK_COL, TARGET_COL

class StockDataset:
    def __init__(self, df):
        required = [DATE_COL, STOCK_COL, "open", "high", "low", TARGET_COL, "volume"]
        missing = set(required) - set(df.columns)
        if missing:
            raise ValueError(f"缺少必要列: {missing}")
        self.df = df.copy().sort_values([STOCK_COL, DATE_COL]).reset_index(drop=True)

    def create_label(self, horizon=5, label_type="rank", clip=0.2):
        """
        创建标签
        - label_type="rank"  : 每日按未来收益分5档 (整数0~4)
        - label_type="quantile" : 同上
        - label_type="raw"   : 原始未来收益 (浮点数，不适用于lambdarank)
        """
        df = self.df.copy()
        df["future_ret"] = df.groupby(STOCK_COL)[TARGET_COL].shift(-horizon) / df[TARGET_COL] - 1
        df["future_ret"] = df["future_ret"].clip(-clip, clip)

        if label_type in ("rank", "quantile"):
            # 按日分组，分为5档 (0~4 整数)，重复值使用 drop 合并
            df["label"] = df.groupby(DATE_COL)["future_ret"].transform(
                lambda x: pd.qcut(x, 5, labels=False, duplicates="drop")
            )
        elif label_type == "raw":
            df["label"] = df["future_ret"]
        else:
            raise ValueError(f"未知的 label_type: {label_type}")

        # 去除无法计算标签的行
        df = df.dropna(subset=["future_ret", "label"])
        self.df = df
        return df

    def get_feature_columns(self):
        exclude = [
            DATE_COL, STOCK_COL, "open", "high", "low", TARGET_COL,
            "future_ret", "label",
            "is_st", "is_limit_up", "is_limit_down", "listed_days",
            "industry", "industry_id", "stock_id", "mcap_bucket"
        ]
        return [c for c in self.df.columns if c not in exclude]