import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

class TransformerAlpha(nn.Module):
    def __init__(self, input_dim, d_model=64, nhead=4, num_layers=2, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = self.input_proj(x)
        x = self.encoder(x)
        x = x[:, -1, :]          # 取最后时间步
        return self.head(x)


class TransformerTrainer:
    def __init__(self, model, lr=1e-3, device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()

    def fit(self, X, y, epochs=20, batch_size=512):
        """X: (days, stocks, features) or Dataset, y: (days, stocks)"""
        if hasattr(X, '__len__') and not isinstance(X, (torch.Tensor, np.ndarray)):
            # Dataset mode
            loader = DataLoader(X, batch_size=batch_size, shuffle=True)
            for epoch in range(epochs):
                self.model.train()
                total_loss = 0
                for x_batch, y_batch in loader:
                    x_batch, y_batch = x_batch.to(self.device), y_batch.to(self.device)
                    pred = self.model(x_batch)
                    loss = self.criterion(pred, y_batch)
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    total_loss += loss.item()
                print(f"[Transformer] Epoch {epoch+1}/{epochs} loss={total_loss/len(loader):.5f}")
        else:
            # Raw array mode: (days, stocks, features), (days, stocks)
            X = torch.FloatTensor(X).to(self.device)
            y = torch.FloatTensor(y).to(self.device)
            n_days, n_stocks, n_features = X.shape
            for epoch in range(epochs):
                self.model.train()
                total_loss = 0
                n_batches = 0
                for d in range(n_days):
                    x_day = X[d].unsqueeze(0)  # (1, stocks, features)
                    y_day = y[d].unsqueeze(1)  # (stocks, 1)
                    pred = self.model(x_day)    # (stocks, 1)
                    loss = self.criterion(pred, y_day)
                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    total_loss += loss.item()
                    n_batches += 1
                print(f"[Transformer] Epoch {epoch+1}/{epochs} loss={total_loss/max(n_batches,1):.5f}")

    def predict(self, x):
        """x: numpy array (batch, seq, features)"""
        self.model.eval()
        with torch.no_grad():
            x = torch.FloatTensor(x).to(self.device)
            return self.model(x).cpu().numpy().flatten()