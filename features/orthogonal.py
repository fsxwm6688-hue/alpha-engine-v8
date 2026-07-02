import pandas as pd
import numpy as np
from sklearn.decomposition import PCA

class Orthogonalizer:
    def __init__(self):
        self.pca = None
        self.cols = None
        self.mean = None
        self.std = None

    def fit(self, df, cols):
        self.cols = cols
        X = df[cols].fillna(0).values
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        X = (X - self.mean) / self.std
        self.pca = PCA(n_components=len(cols))
        self.pca.fit(X)
        return self

    def transform(self, df):
        X = df[self.cols].fillna(0).values
        X = (X - self.mean) / self.std
        Xo = self.pca.transform(X)
        out = df.copy()
        # 新增 pca_0, pca_1... 列，保留原列
        for i in range(Xo.shape[1]):
            out[f"pca_{i}"] = Xo[:, i]
        return out