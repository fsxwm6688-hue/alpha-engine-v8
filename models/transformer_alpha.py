import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class TransformerAlphaV2(nn.Module):
    """
    v8.2 结构化截面 Transformer
    输入:
        x: (B, N, F)  因子特征
        stock_id: (B, N)  股票ID
        industry_id: (B, N)  行业ID
        mcap_bucket: (B, N)  市值分桶ID
    输出:
        score: (B, N)
    """
    def __init__(
        self,
        input_dim,
        num_stocks,
        num_industries,
        num_mcap_bins,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1,
        stock_emb_dim=16,
        industry_emb_dim=8,
        mcap_emb_dim=4
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)

        # 结构嵌入
        self.stock_emb = nn.Embedding(num_stocks, stock_emb_dim)
        self.ind_emb = nn.Embedding(num_industries, industry_emb_dim)
        self.mcap_emb = nn.Embedding(num_mcap_bins, mcap_emb_dim)

        self.struct_proj = nn.Linear(
            stock_emb_dim + industry_emb_dim + mcap_emb_dim,
            d_model
        )

        self.pos = PositionalEncoding(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x, stock_id=None, industry_id=None, mcap_bucket=None):
        B, N, _ = x.shape
        h = self.input_proj(x)

        # 结构信息融合
        s = self.stock_emb(stock_id) if stock_id is not None else torch.zeros(B, N, self.stock_emb.embedding_dim, device=x.device)
        i = self.ind_emb(industry_id) if industry_id is not None else torch.zeros(B, N, self.ind_emb.embedding_dim, device=x.device)
        m = self.mcap_emb(mcap_bucket) if mcap_bucket is not None else torch.zeros(B, N, self.mcap_emb.embedding_dim, device=x.device)

        struct = torch.cat([s, i, m], dim=-1)
        struct = self.struct_proj(struct)

        h = h + struct
        h = self.pos(h)
        h = self.encoder(h)
        return self.head(h).squeeze(-1)


class TransformerTrainer:
    def __init__(self, model, lr=1e-3, device="cpu"):
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def fit(self, X, sid, ind, mcap, y, epochs=5, batch_size=256):
        """
        X: (days, N, F)
        sid, ind, mcap: (days, N)
        y: (days, N)
        """
        X_t = torch.FloatTensor(X).to(self.device)
        sid_t = torch.LongTensor(sid).to(self.device)
        ind_t = torch.LongTensor(ind).to(self.device)
        mcap_t = torch.LongTensor(mcap).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)

        n_days = X_t.shape[0]
        for epoch in range(epochs):
            self.model.train()
            total_loss = 0
            for d in range(n_days):
                x_day = X_t[d].unsqueeze(0)        # (1, N, F)
                sid_day = sid_t[d].unsqueeze(0)    # (1, N)
                ind_day = ind_t[d].unsqueeze(0)
                mcap_day = mcap_t[d].unsqueeze(0)
                y_day = y_t[d].unsqueeze(0)        # (1, N)

                pred = self.model(x_day, sid_day, ind_day, mcap_day)
                loss = self.loss_fn(pred, y_day)
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                total_loss += loss.item()
            print(f"[Transformer] Epoch {epoch+1}/{epochs} loss={total_loss/max(n_days,1):.5f}")

    def predict(self, x, sid, ind, mcap):
        """
        x: (batch, N, F)  通常为 (1, N, F) 或 (days, N, F)
        sid, ind, mcap: (batch, N)
        返回 numpy (batch, N) 或 (1, N) → 扁平后 (N,)
        """
        self.model.eval()
        with torch.no_grad():
            x_t = torch.FloatTensor(x).to(self.device)
            sid_t = torch.LongTensor(sid).to(self.device)
            ind_t = torch.LongTensor(ind).to(self.device)
            mcap_t = torch.LongTensor(mcap).to(self.device)
            out = self.model(x_t, sid_t, ind_t, mcap_t).cpu().numpy()
        return out