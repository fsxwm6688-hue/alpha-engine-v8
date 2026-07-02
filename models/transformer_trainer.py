import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

class TransformerTrainer:
    def __init__(self, model, lr=1e-3, device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def fit(self, X_train, y_train, epochs=10, batch_size=256):
        """
        X_train: (num_dates, num_stocks, features)
        y_train: (num_dates, num_stocks)  or (num_dates,)
        """
        if y_train.ndim == 1:
            # 如果 y 是日度均值，需要复制到每只股票（实际使用时可统一为 (dates, stocks)）
            y_train = y_train[:, None].repeat(1, X_train.shape[1])

        ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32)
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        for _ in range(epochs):
            self.model.train()
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                self.opt.zero_grad()
                pred = self.model(x)            # (B, N)
                loss = self.loss_fn(pred, y)
                loss.backward()
                self.opt.step()

    def predict(self, X):
        """返回日度股票预测值 (dates, stocks)"""
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(X, dtype=torch.float32).to(self.device)
            return self.model(x).cpu().numpy()       # (B, N)