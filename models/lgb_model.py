import lightgbm as lgb
import joblib
from pathlib import Path

class LGBRankModel:
    def __init__(self, params=None):
        default = {
            "objective": "lambdarank",
            "metric": "ndcg",
            "boosting_type": "gbdt",
            "num_leaves": 31,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "verbose": -1,
            "random_state": 42,
        }
        if params:
            default.update(params)
        self.params = default
        self.model = None
        self.feature_names = None

    def fit(self, X_train, y_train, X_val=None, y_val=None, group_train=None, group_val=None,
            num_boost_round=300, early_stopping=50):
        self.feature_names = list(X_train.columns)
        train_data = lgb.Dataset(X_train, label=y_train, group=group_train)
        valid_sets = [train_data]
        if X_val is not None:
            val_data = lgb.Dataset(X_val, label=y_val, group=group_val, reference=train_data)
            valid_sets.append(val_data)
        self.model = lgb.train(self.params, train_data, num_boost_round=num_boost_round,
                               valid_sets=valid_sets,
                               callbacks=[lgb.early_stopping(early_stopping), lgb.log_evaluation(50)])
        return self

    def predict(self, X):
        return self.model.predict(X[self.feature_names])

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": self.feature_names}, path)

    def load(self, path):
        data = joblib.load(path)
        self.model = data["model"]
        self.feature_names = data["features"]
        return self