import torch
import torch.nn as nn
import numpy as np

class OnlineLearner:
    def __init__(self, model, lr=1e-4, device="cpu", buffer_size=100):
        self.model = model.to(device)
        self.device = device
        self.opt = torch.optim.Adam(model.parameters(), lr=lr)
        self.criterion = nn.MSELoss()
        self.buffer_x = []
        self.buffer_y = []
        self.buffer_size = buffer_size

    def update(self, x, y):
        self.buffer_x.append(x)
        self.buffer_y.append(y)
        if len(self.buffer_x) > self.buffer_size:
            self.buffer_x.pop(0)
            self.buffer_y.pop(0)

        if len(self.buffer_x) < 10:
            return

        idx = np.random.choice(len(self.buffer_x), min(32, len(self.buffer_x)), replace=False)
        X_batch = torch.FloatTensor(np.array([self.buffer_x[i] for i in idx])).to(self.device)
        X_batch = X_batch.view(-1, X_batch.size(-1))
        y_batch = torch.FloatTensor(np.array([self.buffer_y[i] for i in idx])).to(self.device)
        y_batch = y_batch.view(-1, 1)

        self.model.train()
        self.opt.zero_grad()
        pred = self.model(X_batch)
        loss = self.criterion(pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        return loss.item()