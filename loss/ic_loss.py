import torch
import torch.nn as nn

class ICLoss(nn.Module):
    def forward(self, pred, target):
        pred = pred - pred.mean()
        target = target - target.mean()
        cov = torch.sum(pred * target)
        std_pred = torch.sqrt(torch.sum(pred ** 2) + 1e-8)
        std_target = torch.sqrt(torch.sum(target ** 2) + 1e-8)
        ic = cov / (std_pred * std_target)
        return -ic