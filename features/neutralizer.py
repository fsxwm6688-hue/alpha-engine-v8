import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge

class FeatureNeutralizer:
    def __init__(self, industry_col="industry", mcap_col="log_mcap", alpha=1.0):
        self.industry_col = industry_col
        self.mcap_col = mcap_col
        self.alpha = alpha
        self.models = {}
        self.industry_columns = None

    def fit(self, df, factor_cols):
        dates = sorted(df["date"].unique())
        if len(dates) > 252:
            dates = dates[-252:]
        train_data = df[df["date"].isin(dates)]

        has_mcap = self.mcap_col in train_data.columns
        has_industry = self.industry_col in train_data.columns

        if not has_mcap and not has_industry:
            return

        if has_industry:
            check_cols = [factor_cols[0]]
            if has_mcap and self.mcap_col != factor_cols[0]:
                check_cols.append(self.mcap_col)
            if self.industry_col != factor_cols[0] and self.industry_col not in check_cols:
                check_cols.append(self.industry_col)
            available = list(dict.fromkeys(c for c in check_cols if c in train_data.columns))
            tmp = train_data[available].dropna()
            if len(tmp) < 20:
                return
            dummies = pd.get_dummies(tmp[self.industry_col], drop_first=True)
            self.industry_columns = dummies.columns.unique()

        for col in factor_cols:
            if col not in train_data.columns:
                continue
            need_cols = [col]
            if has_mcap and self.mcap_col != col:
                need_cols.append(self.mcap_col)
            if has_industry:
                need_cols.append(self.industry_col)
            sub = train_data[need_cols].dropna()
            if len(sub) < 20:
                continue
            X_parts = []
            if has_mcap and self.mcap_col != col:
                X_parts.append(sub[self.mcap_col].values.reshape(-1, 1))
            if has_industry:
                dummies = pd.get_dummies(sub[self.industry_col], drop_first=True)
                dummies = dummies.loc[:, ~dummies.columns.duplicated()]
                if self.industry_columns is not None:
                    clean_cols = self.industry_columns[~self.industry_columns.duplicated()]
                    dummies = dummies.reindex(columns=clean_cols, fill_value=0)
                X_parts.append(dummies.values)
            if not X_parts:
                df[col + "_neu"] = sub[col].values
                continue
            X = np.hstack(X_parts) if len(X_parts) > 1 else X_parts[0]
            y = sub[col].values
            model = Ridge(alpha=self.alpha, fit_intercept=True)
            model.fit(X, y)
            self.models[col] = model

    def transform(self, df):
        df = df.copy()
        has_mcap = self.mcap_col in df.columns
        has_industry = self.industry_col in df.columns
        for col, model in self.models.items():
            if col not in df.columns:
                continue
            need_cols = [col]
            if has_mcap and self.mcap_col != col:
                need_cols.append(self.mcap_col)
            if has_industry:
                need_cols.append(self.industry_col)
            sub = df[need_cols].dropna()
            if len(sub) == 0:
                continue
            X_parts = []
            if has_mcap and self.mcap_col != col:
                X_parts.append(sub[self.mcap_col].values.reshape(-1, 1))
            if has_industry:
                dummies = pd.get_dummies(sub[self.industry_col], drop_first=True)
                dummies = dummies.loc[:, ~dummies.columns.duplicated()]
                if self.industry_columns is not None:
                    clean_cols = self.industry_columns[~self.industry_columns.duplicated()]
                    dummies = dummies.reindex(columns=clean_cols, fill_value=0)
                X_parts.append(dummies.values)
            if not X_parts:
                continue
            X = np.hstack(X_parts) if len(X_parts) > 1 else X_parts[0]
            pred = model.predict(X)
            df.loc[sub.index, col + "_neu"] = sub[col].values - pred
        return df