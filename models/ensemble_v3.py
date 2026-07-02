import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .mlp_model import MLPModel

class MLPTrainer:
    def __init__(self, model, lr=0.001, device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = torch.nn.MSELoss()

    def fit(self, X_train, y_train, X_val, y_val, epochs=30, batch_size=512, patience=5):
        train_ds = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train).unsqueeze(1))
        val_ds = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val).unsqueeze(1))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size)
        best_loss = float('inf')
        wait = 0
        for epoch in range(epochs):
            self.model.train()
            for x, y in train_loader:
                x, y = x.to(self.device), y.to(self.device)
                self.optimizer.zero_grad()
                pred = self.model(x)
                loss = self.criterion(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
            val_loss = self.evaluate(val_loader)
            if val_loss < best_loss:
                best_loss = val_loss
                wait = 0
                torch.save(self.model.state_dict(), "best_mlp.pt")
            else:
                wait += 1
                if wait >= patience:
                    break
        self.model.load_state_dict(torch.load("best_mlp.pt"))

    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                pred = self.model(x)
                loss = self.criterion(pred, y)
                total_loss += loss.item()
        return total_loss / len(loader)


class AdaptiveEnsemble:
    def __init__(self, models, gating, device="cpu"):
        self.models = models
        self.gating = gating
        self.device = device

    def predict(self, X_dict, df):
        preds = {}
        for name, model in self.models.items():
            if name == "lgb":
                preds[name] = model.predict(X_dict[name])
            elif name == "mlp":
                model.eval()
                with torch.no_grad():
                    x = torch.FloatTensor(X_dict[name])
                    preds[name] = model(x).numpy().flatten()
            elif name == "ridge":
                preds[name] = model.predict(X_dict[name])
            elif name == "transformer":
                # 简化处理，实际应由 engine 重构
                preds[name] = np.zeros(len(df))

        vol = df["vol_regime"].mean() if "vol_regime" in df.columns else 0.0
        w = self.gating.weights(vol_regime=vol)

        base = np.zeros(len(df))
        for name, p in preds.items():
            base += w.get(name, 0) * np.nan_to_num(p, nan=0.0)
        return base