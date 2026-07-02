import numpy as np
from sklearn.linear_model import Ridge

class RidgeAlphaModel:
    def __init__(self, alpha=1.0):
        self.model = Ridge(alpha=alpha, fit_intercept=True)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)