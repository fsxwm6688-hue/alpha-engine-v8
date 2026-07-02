import pandas as pd
import numpy as np
import torch
from data import DataPreprocessor, StockDataset, purged_walk_forward_split
from features import FactorGenerator, FeatureNeutralizer, Orthogonalizer, market_beta_neutralize
from features.risk_gating import RiskAwareGating
from features.selection_v2 import DynamicICSelector
from models import LGBRankModel, MLPModel, RidgeAlphaModel
from models.transformer_alpha import TransformerAlphaV2, TransformerTrainer
from models.online_learner import OnlineLearner
from models.ensemble_v8 import RegimeEnsembleV8
from models.ensemble_v3 import MLPTrainer
from models.portfolio_optimizer import PortfolioOptimizer
from regime.regime_switch import RegimeSwitch
from backtest import BacktestEngineV2
from config import *

def cross_sectional_zscore(df, cols):
    df = df.copy()
    for c in cols:
        df[c] = df.groupby(DATE_COL)[c].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
    return df

def rank_ic(df, col, label):
    tmp = df[[col, label]].dropna()
    if len(tmp) < 10:
        return np.nan
    return tmp[col].rank().corr(tmp[label].rank())

def build_3d(df, feature_cols):
    dates = sorted(df[DATE_COL].unique())
    X_list, idx_list, sid_list, ind_list, mcap_list = [], [], [], [], []
    for d in dates:
        g = df[df[DATE_COL] == d].sort_values(STOCK_COL)
        X_list.append(g[feature_cols].values)
        idx_list.append(g.index)
        sid_list.append(g["stock_id"].values)
        ind_list.append(g["industry_id"].values)
        mcap_list.append(g["mcap_bucket"].values)
    return (
        np.array(X_list, dtype=np.float32),
        np.array(sid_list, dtype=np.int64),
        np.array(ind_list, dtype=np.int64),
        np.array(mcap_list, dtype=np.int64),
        idx_list
    )

class AlphaEngineV8:
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.factor_gen = FactorGenerator()
        self.lgb = LGBRankModel(LGB_PARAMS)
        self.mlp = None
        self.linear = RidgeAlphaModel()
        self.transformer = None
        self.gating = RiskAwareGating()
        self.selector = DynamicICSelector(window=IC_WINDOW, top_k=IC_TOP_K, alpha=IC_EWMA_ALPHA)
        self.regime_detector = RegimeSwitch()
        self.portfolio_opt = PortfolioOptimizer(
            max_weight=MAX_POSITION_WEIGHT,
            max_turnover=MAX_TURNOVER_PER_STEP
        )
        self.online_mlp = None
        self.feature_store = None
        self.raw_factor_cols = None
        # 保存最后一次的变换对象和因子选择
        self.last_neutralizer = None
        self.last_orthogonalizer = None
        self.last_selected_neu = None

    def prepare_data(self, df):
        df = self.preprocessor.run(df, handle_outliers=True)
        df = self.factor_gen.generate_all(df)
        dataset = StockDataset(df)
        df = dataset.create_label(horizon=LABEL_HORIZON, label_type=LABEL_TYPE)
        self.raw_factor_cols = dataset.get_feature_columns()
        df = df.dropna(subset=self.raw_factor_cols + ["label"])

        df["stock_id"] = df[STOCK_COL].astype("category").cat.codes
        if "industry" in df.columns:
            df["industry_id"] = df["industry"].astype("category").cat.codes
        else:
            df["industry_id"] = 0
        df["mcap_bucket"] = pd.qcut(df["market_cap"].fillna(0), q=10, labels=False, duplicates="drop")
        df["mcap_bucket"] = df["mcap_bucket"].fillna(0).astype(int)

        df["mkt_ret"] = df.groupby(DATE_COL)["ret_1d"].transform("mean")
        print(f"数据准备完成，原始因子: {len(self.raw_factor_cols)}")
        return df

    def walk_forward_train(self, df):
        dates = sorted(df[DATE_COL].unique())
        splits = purged_walk_forward_split(dates, WALKFORWARD["train_window"],
                                           WALKFORWARD["test_window"],
                                           embargo=max(WALKFORWARD["embargo"], LABEL_HORIZON*2))
        for i, (train_dates, test_dates) in enumerate(splits):
            print(f"\n=== Fold {i+1}/{len(splits)} ===")
            tr = df[df[DATE_COL].isin(train_dates)].copy()
            te = df[df[DATE_COL].isin(test_dates)].copy()

            neutralizer = FeatureNeutralizer()
            neutralizer.fit(tr, self.raw_factor_cols)
            tr = neutralizer.transform(tr)
            te = neutralizer.transform(te)

            neu_cols = [c + "_neu" for c in self.raw_factor_cols]
            neu_cols = [c for c in neu_cols if c in tr.columns]

            train_dates_sorted = sorted(train_dates)
            recent_train_dates = train_dates_sorted[-IC_WINDOW:] if len(train_dates_sorted) > IC_WINDOW else train_dates_sorted
            tr_recent = tr[tr[DATE_COL].isin(recent_train_dates)]
            selected_neu = self.selector.select(tr_recent, neu_cols, "label", DATE_COL) if len(tr_recent) > 0 else neu_cols[:IC_TOP_K]
            print(f"  选择因子数: {len(selected_neu)}")

            orth = Orthogonalizer()
            orth.fit(tr, selected_neu)
            tr = orth.transform(tr)
            te = orth.transform(te)
            pca_cols = [f"pca_{j}" for j in range(len(selected_neu))]

            feature_cols = selected_neu + pca_cols
            self.feature_store = feature_cols
            # 保存最后一次的变换对象和所选因子，供回测使用
            self.last_neutralizer = neutralizer
            self.last_orthogonalizer = orth
            self.last_selected_neu = selected_neu

            tr = market_beta_neutralize(tr, selected_neu, "mkt_ret")
            te = market_beta_neutralize(te, selected_neu, "mkt_ret")

            tr = cross_sectional_zscore(tr, feature_cols)
            te = cross_sectional_zscore(te, feature_cols)

            X_tr = tr[feature_cols].values.astype(np.float32)
            y_tr = tr["label"].values.astype(np.float32)
            X_te = te[feature_cols].values.astype(np.float32)
            y_te = te["label"].values.astype(np.float32)

            tr_df = tr[feature_cols + ["label", DATE_COL]]
            te_df = te[feature_cols + ["label", DATE_COL]]
            group_tr = tr_df.groupby(DATE_COL).size().values
            group_val = te_df.groupby(DATE_COL).size().values
            self.lgb.fit(tr_df[feature_cols], y_tr, X_val=te_df[feature_cols], y_val=y_te,
                         group_train=group_tr, group_val=group_val, num_boost_round=150, early_stopping=20)

            mlp_net = MLPModel(len(feature_cols), hidden=64)
            mlp_trainer = MLPTrainer(mlp_net, lr=0.001, device=DEVICE)
            mlp_trainer.fit(X_tr, y_tr, X_te, y_te, epochs=30, batch_size=512, patience=5)
            self.mlp = mlp_net

            self.linear.fit(X_tr, y_tr)

            # ---------- 结构化截面 Transformer ----------
            X_tr_t, sid_tr, ind_tr, mcap_tr, _ = build_3d(tr, feature_cols)
            X_te_t, sid_te, ind_te, mcap_te, te_idx = build_3d(te, feature_cols)
            y_tr_t = np.array([tr[tr[DATE_COL]==d]["label"].values for d in sorted(tr[DATE_COL].unique())])
            y_te_t = np.array([te[te[DATE_COL]==d]["label"].values for d in sorted(te[DATE_COL].unique())])

            tf_model = TransformerAlphaV2(
                input_dim=len(feature_cols),
                num_stocks=TRANSFORMER_CONFIG["n_stocks"],
                num_industries=TRANSFORMER_CONFIG["n_industry"],
                num_mcap_bins=TRANSFORMER_CONFIG["num_mcap_bins"],
                d_model=TRANSFORMER_CONFIG["d_model"],
                nhead=TRANSFORMER_CONFIG["nhead"],
                num_layers=TRANSFORMER_CONFIG["num_layers"],
                dropout=TRANSFORMER_CONFIG["dropout"]
            )
            tf_trainer = TransformerTrainer(tf_model, lr=TRANSFORMER_CONFIG["lr"], device=DEVICE)
            tf_trainer.fit(X_tr_t, sid_tr, ind_tr, mcap_tr, y_tr_t, epochs=TRANSFORMER_CONFIG["epochs"])
            self.transformer = tf_model

            # ---------- 计算各模型 IC ----------
            te_df["lgb_pred"] = self.lgb.predict(te_df[feature_cols])
            with torch.no_grad():
                te_df["mlp_pred"] = mlp_net(torch.FloatTensor(X_te)).numpy().flatten()
            te_df["ridge_pred"] = self.linear.predict(X_te)

            with torch.no_grad():
                tf_pred = tf_model(
                    torch.FloatTensor(X_te_t),
                    torch.LongTensor(sid_te),
                    torch.LongTensor(ind_te),
                    torch.LongTensor(mcap_te)
                ).cpu().numpy()                     # shape: (days, stocks)

            te_df["tf_pred"] = np.nan
            sorted_dates = sorted(te[DATE_COL].unique())
            for j, d in enumerate(sorted_dates):
                day_mask = te[DATE_COL] == d
                te_df.loc[day_mask, "tf_pred"] = tf_pred[j]

            daily_ic_lgb = te_df.groupby(DATE_COL).apply(lambda g: rank_ic(g, "lgb_pred", "label")).mean()
            daily_ic_mlp = te_df.groupby(DATE_COL).apply(lambda g: rank_ic(g, "mlp_pred", "label")).mean()
            daily_ic_ridge = te_df.groupby(DATE_COL).apply(lambda g: rank_ic(g, "ridge_pred", "label")).mean()
            daily_ic_tf = te_df.groupby(DATE_COL).apply(lambda g: rank_ic(g, "tf_pred", "label")).mean()

            self.gating.update_ic("lgb", daily_ic_lgb)
            self.gating.update_ic("mlp", daily_ic_mlp)
            self.gating.update_ic("ridge", daily_ic_ridge)
            self.gating.update_ic("transformer", daily_ic_tf)

            print(f"  IC: LGB={daily_ic_lgb:.4f}, MLP={daily_ic_mlp:.4f}, Ridge={daily_ic_ridge:.4f}, TF={daily_ic_tf:.4f}")

            self.online_mlp = OnlineLearner(self.mlp, lr=ONLINE_LR, device=DEVICE)

            self.last_neutralizer = neutralizer
            self.last_orthogonalizer = orth
            self.last_selected_neu = selected_neu

    def backtest(self, df, start_date=None):
        if start_date:
            df = df[df[DATE_COL] >= start_date].copy()
        else:
            df = df.copy()

        if self.last_neutralizer is None or self.last_orthogonalizer is None or self.last_selected_neu is None:
            raise RuntimeError("请先完成训练（walk_forward_train），以保存必要的变换对象。")

        # 对测试数据执行与训练相同的变换流水线
        df = self.last_neutralizer.transform(df)
        df = self.last_orthogonalizer.transform(df)
        pca_cols = [f"pca_{j}" for j in range(len(self.last_selected_neu))]
        feature_cols = self.last_selected_neu + pca_cols
        if "mkt_ret" not in df.columns:
            df["mkt_ret"] = df.groupby(DATE_COL)["ret_1d"].transform("mean")
        df = market_beta_neutralize(df, self.last_selected_neu, "mkt_ret")
        df = cross_sectional_zscore(df, feature_cols)
        self.feature_store = feature_cols

        dates = sorted(df[DATE_COL].unique())
        prev_weights = None
        daily_results = []

        for i, date in enumerate(dates):
            day = df[df[DATE_COL] == date]
            if len(day) < 10:
                continue

            if i >= REGIME_WINDOW:
                hist_rets = df[df[DATE_COL] < date]["ret_1d"].tail(REGIME_WINDOW).values
                hist_vols = df[df[DATE_COL] < date]["volume"].tail(REGIME_WINDOW).values
            else:
                hist_rets = day["ret_1d"].values
                hist_vols = day["volume"].values
            regime = self.regime_detector.detect(hist_rets, hist_vols)

            X_lgb = day[feature_cols]
            X_mlp = day[feature_cols].values.astype(np.float32)
            X_ridge = day[feature_cols].values.astype(np.float32)

            day_3d = np.expand_dims(day[feature_cols].values, axis=0)
            sid_day = np.expand_dims(day["stock_id"].values, axis=0)
            ind_day = np.expand_dims(day["industry_id"].values, axis=0)
            mcap_day = np.expand_dims(day["mcap_bucket"].values, axis=0)

            X_dict = {
                "lgb": X_lgb,
                "mlp": X_mlp,
                "ridge": X_ridge,
                "transformer": (day_3d, sid_day, ind_day, mcap_day),
                "transformer_idx": [day.index]
            }

            ensemble = RegimeEnsembleV8(
                {"lgb": self.lgb, "mlp": self.mlp, "ridge": self.linear, "transformer": self.transformer},
                self.gating,
                self.regime_detector
            )
            scores, _ = ensemble.predict(X_dict, day)

            if i > 0:
                self.gating.update_returns(daily_results[-1]["daily_ret"])

            weights = self.portfolio_opt.optimize(scores, prev_weights=prev_weights)

            day_ret = (day["ret_1d"].values @ weights) if "ret_1d" in day.columns else 0.0
            cost = 0.001 * np.sum(np.abs(weights - prev_weights)) if prev_weights is not None else 0.0
            net_ret = day_ret - cost

            daily_results.append({
                "date": date,
                "nav": 1.0 + net_ret if i == 0 else daily_results[-1]["nav"] * (1 + net_ret),
                "daily_ret": net_ret
            })
            prev_weights = weights

            if self.online_mlp is not None:
                self.online_mlp.update(X_mlp, day["ret_1d"].values)

        return pd.DataFrame(daily_results)