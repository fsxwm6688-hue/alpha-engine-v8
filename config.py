from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "saved"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DATA_PATH = DATA_DIR / "stock_data.csv"
DATE_COL = "date"
STOCK_COL = "stock"
TARGET_COL = "close"

LABEL_HORIZON = 5
LABEL_TYPE = "rank"

FACTOR_WINDOWS = [5, 10, 20, 60]
MAX_CORRELATION = 0.85

IC_WINDOW = 60
IC_TOP_K = 50
IC_EWMA_ALPHA = 0.1

LGB_PARAMS = {
    "objective": "lambdarank",
    "metric": "ndcg",
    "ndcg_eval_at": [10, 20, 50],
    "boosting_type": "gbdt",
    "num_leaves": 31,
    "learning_rate": 0.05,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "min_data_in_leaf": 100,
    "lambda_l1": 0.1,
    "lambda_l2": 0.1,
    "verbose": -1,
    "random_state": 42,
    "num_threads": 4
}

BACKTEST_CONFIG = {
    "initial_cash": 1_000_000,
    "topk": 50,
    "commission": 0.0003,
    "stamp_tax": 0.001,
    "slippage_factor": 0.002,
    "impact_factor": 0.1,
    "max_weight": 0.05,
    "rebalance_freq": 5,
    "max_turnover": 0.3,
    "execution_noise": 0.3,
    "fill_prob_factor": 0.5
}

WALKFORWARD = {
    "train_window": 252,
    "test_window": 63,
    "embargo": 5
}

# ============== Transformer Alpha ==============
TRANSFORMER_CONFIG = {
    "seq_len": 20,
    "d_model": 64,
    "nhead": 4,
    "num_layers": 2,
    "dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 512,
    "epochs": 20,
    "n_stocks": 5000,          # 数据中股票总数上限
    "n_industry": 32,          # 行业类别数上限
    "num_mcap_bins": 10        # 市值分桶数量（用于 embedding）
}

# ============== v8.1 实盘 ==============
ONLINE_LR = 1e-4
RISK_MAX_LEVERAGE = 1.0           # 净杠杆上限
RISK_MAX_DRAWDOWN = 0.15          # 触发降仓的回撤阈值
MAX_POSITION_WEIGHT = 0.1         # 单票最大权重
MAX_TURNOVER_PER_STEP = 0.2       # 单次换手率上限
REGIME_WINDOW = 20
VOL_SCALE_LOOKBACK = 20           # 波动率缩放回看天数

DEVICE = "cpu"
TRAIN_TEST_SPLIT_DATE = "2023-06-01"