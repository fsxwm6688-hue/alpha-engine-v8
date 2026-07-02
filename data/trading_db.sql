-- ============================================================
-- 量化交易 + 神经网络训练数据库 Schema (SQLite)
-- ============================================================

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ------------------------------------------------------------
-- 1. 标的 / 交易对信息
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS symbols (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT    NOT NULL UNIQUE,          -- e.g. 'BTCUSDT', 'AAPL'
    base_asset  TEXT,                              -- 'BTC'
    quote_asset TEXT,                              -- 'USDT'
    asset_type  TEXT    CHECK(asset_type IN ('crypto', 'stock', 'forex', 'futures', 'index')),
    exchange    TEXT,                              -- 'binance', 'yahoo', 'tushare'
    status      TEXT    DEFAULT 'active' CHECK(status IN ('active', 'delisted', 'halted')),
    created_at  TEXT    DEFAULT (datetime('now'))
);

-- ------------------------------------------------------------
-- 2. 原始行情数据 (OHLCV)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS market_data (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol_id   INTEGER NOT NULL REFERENCES symbols(id),
    timestamp   INTEGER NOT NULL,                 -- Unix ms / 交易所时间戳
    timeframe   TEXT    NOT NULL CHECK(timeframe IN ('1m','5m','15m','30m','1h','2h','4h','1d','1w')),
    open        REAL    NOT NULL,
    high        REAL    NOT NULL,
    low         REAL    NOT NULL,
    close       REAL    NOT NULL,
    volume      REAL    NOT NULL,
    amount      REAL,                              -- 成交额（元）
    trade_count INTEGER,                           -- tick级成交笔数（可选）
    vwap        REAL,                              -- 成交量加权均价（可选）
    UNIQUE(symbol_id, timestamp, timeframe)
);
CREATE INDEX IF NOT EXISTS idx_market_data_lookup
    ON market_data(symbol_id, timeframe, timestamp DESC);

-- ------------------------------------------------------------
-- 3. 工程特征 (Feature Store)
--    存算好的特征，避免重复计算，方便训练时直接拉取
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS features (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol_id     INTEGER NOT NULL REFERENCES symbols(id),
    timestamp     INTEGER NOT NULL,               -- 对应 bar 的 close_time
    feature_name  TEXT    NOT NULL,               -- e.g. 'rsi_14', 'ma_20', 'bb_upper'
    value         REAL    NOT NULL,
    UNIQUE(symbol_id, timestamp, feature_name)
);
CREATE INDEX IF NOT EXISTS idx_features_fetch
    ON features(symbol_id, feature_name, timestamp DESC);

-- ------------------------------------------------------------
-- 4. 特征元数据 / 特征定义
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS feature_defs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    description TEXT,
    category    TEXT    CHECK(category IN ('momentum', 'volatility', 'volume', 'pattern', 'macro', 'custom')),
    params      TEXT,                              -- JSON 参数快照
    created_at  TEXT    DEFAULT (datetime('now'))
);

-- ------------------------------------------------------------
-- 5. 训练任务记录 (Experiment Tracking)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS training_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_name        TEXT,
    model_type      TEXT    NOT NULL,             -- 'lstm', 'transformer', 'xgboost', 'cnn1d', 'resnet1d' ...
    feature_list    TEXT,                          -- 逗号分隔 feature_name 列表
    target_col      TEXT    DEFAULT 'return_1',
    symbol_ids      TEXT,                          -- json array: [1,2,3]
    train_start     INTEGER,
    train_end       INTEGER,
    val_start       INTEGER,
    val_end         INTEGER,
    test_start      INTEGER,
    test_end        INTEGER,
    hyperparams     TEXT,                          -- JSON
    dataset_hash    TEXT,                          -- 数据一致性校验
    model_path      TEXT,                          -- 模型权重保存路径 (.pt / .pkl)
    scaler_path     TEXT,                          -- Scaler 保存路径
    status          TEXT    DEFAULT 'pending' CHECK(status IN ('pending','running','completed','failed')),
    train_loss      REAL,
    val_loss        REAL,
    test_metrics    TEXT,                          -- JSON: {sharpe, mse, mae, accuracy, ...}
    started_at      TEXT,
    finished_at     TEXT,
    notes           TEXT,
    created_at      TEXT    DEFAULT (datetime('now'))
);

-- ------------------------------------------------------------
-- 6. 模型预测结果
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES training_runs(id),
    symbol_id       INTEGER NOT NULL REFERENCES symbols(id),
    timestamp       INTEGER NOT NULL,              -- bar 收盘时间
    predicted_value REAL,                           -- 回归：预测值
    predicted_class INTEGER,                        -- 分类：0/1/-1
    confidence      REAL,                           -- 置信度 / 概率
    actual_value    REAL,                           -- 实际值（后验录入，供回测评估）
    direction_hit   INTEGER,                        -- 方向判断是否命中（后验）
    UNIQUE(run_id, symbol_id, timestamp)
);
CREATE INDEX IF NOT EXISTS idx_pred_lookup
    ON predictions(run_id, symbol_id, timestamp);

-- ------------------------------------------------------------
-- 7. 策略与交易信号
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS signals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol_id   INTEGER NOT NULL REFERENCES symbols(id),
    timestamp   INTEGER NOT NULL,
    strategy    TEXT    NOT NULL,                  -- 策略名称
    signal      INTEGER NOT NULL CHECK(signal IN (-1, 0, 1)),  -- 做空/持有/做多
    confidence  REAL    DEFAULT 1.0,
    price       REAL,                              -- 信号产生时的价格
    run_id      INTEGER REFERENCES training_runs(id),
    created_at  TEXT    DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_signal_lookup
    ON signals(symbol_id, strategy, timestamp DESC);

-- ------------------------------------------------------------
-- 8. 交易记录 (模拟 / 实盘)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol_id   INTEGER NOT NULL REFERENCES symbols(id),
    timestamp   INTEGER NOT NULL,                  -- 开仓时间
    side        TEXT    NOT NULL CHECK(side IN ('buy','sell','short','cover')),
    price       REAL    NOT NULL,
    qty         REAL    NOT NULL,
    order_type  TEXT    DEFAULT 'market' CHECK(order_type IN ('market','limit','stop')),
    fee         REAL    DEFAULT 0,
    fee_asset   TEXT    DEFAULT 'USDT',
    pnl         REAL,                              -- 平仓时才填入
    pnl_pct     REAL,                              -- 平仓收益率 %
    close_ts    INTEGER,                            -- 平仓时间
    close_price REAL,                              -- 平仓价格
    strategy    TEXT,                              -- 所属策略
    run_id      INTEGER REFERENCES training_runs(id),
    notes       TEXT,
    created_at  TEXT    DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_trade_strategy
    ON trades(strategy, timestamp);

-- ------------------------------------------------------------
-- 9. 回测结果摘要
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS backtest_results (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER REFERENCES training_runs(id),
    strategy        TEXT    NOT NULL,
    symbol_ids      TEXT,                          -- JSON array
    start_ts        INTEGER,
    end_ts          INTEGER,
    initial_capital REAL,
    final_capital   REAL,
    total_return    REAL,
    annual_return   REAL,
    max_drawdown    REAL,
    sharpe_ratio    REAL,
    sortino_ratio   REAL,
    win_rate        REAL,
    total_trades    INTEGER,
    profit_factor   REAL,
    config_json     TEXT,                           -- 策略参数 JSON
    created_at      TEXT    DEFAULT (datetime('now'))
);

-- ------------------------------------------------------------
-- 10. 系统日志 / 数据导入追踪
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS data_import_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    source      TEXT    NOT NULL,                  -- 'binance_rest', 'csv', 'websocket'
    symbol_id   INTEGER REFERENCES symbols(id),
    timeframe   TEXT,
    start_ts    INTEGER,
    end_ts      INTEGER,
    rows_count  INTEGER,
    status      TEXT    DEFAULT 'success',
    error_msg   TEXT,
    created_at  TEXT    DEFAULT (datetime('now'))
);

-- ============================================================
-- 视图：方便训练集快速查询
-- ============================================================
CREATE VIEW IF NOT EXISTS v_training_features AS
SELECT
    md.symbol_id,
    md.timestamp,
    md.timeframe,
    md.open,
    md.high,
    md.low,
    md.close,
    md.volume,
    f.feature_name,
    f.value
FROM market_data md
JOIN features f ON f.symbol_id = md.symbol_id AND f.timestamp = md.timestamp;
