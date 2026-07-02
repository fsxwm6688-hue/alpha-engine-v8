import pandas as pd
from engine_v8 import AlphaEngineV8
from config import DATA_PATH

engine = AlphaEngineV8()
df = pd.read_csv(DATA_PATH)
df = engine.prepare_data(df)          # 接收处理后的 df
engine.walk_forward_train(df)
print("训练完成")