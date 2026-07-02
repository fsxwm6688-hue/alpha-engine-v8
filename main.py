import pandas as pd
from engine_v8 import AlphaEngineV8
from config import DATA_PATH, TRAIN_TEST_SPLIT_DATE
from backtest.metrics import PerformanceMetrics

engine = AlphaEngineV8()
df = pd.read_csv(DATA_PATH)
df = engine.prepare_data(df)          # 接收处理后的 df
engine.walk_forward_train(df)

test_df = df[df["date"] >= TRAIN_TEST_SPLIT_DATE]
results = engine.backtest(test_df)
if len(results) > 0:
    equity = results.set_index("date")["nav"]
    print(PerformanceMetrics.calculate(equity))
    results.to_csv("v8_2_backtest.csv", index=False)