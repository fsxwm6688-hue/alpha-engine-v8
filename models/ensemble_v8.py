import numpy as np
import torch

class RegimeEnsembleV8:
    def __init__(self, models, gating, regime_detector, device="cpu"):
        self.models = models
        self.gating = gating
        self.regime_detector = regime_detector
        self.device = device
        self.regime_weights = {
            "low_vol_trend":    {"lgb":0.4, "transformer":0.35, "mlp":0.15, "ridge":0.1},
            "high_vol_trend":   {"transformer":0.5, "mlp":0.25, "ridge":0.15, "lgb":0.1},
            "crash":            {"ridge":0.6, "mlp":0.3, "lgb":0.1},
            "mean_reversion":   {"lgb":0.5, "ridge":0.3, "mlp":0.2},
            "unknown":          {"lgb":0.35, "mlp":0.2, "ridge":0.2, "transformer":0.25}
        }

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
                x_data = X_dict.get("transformer")
                idx_list = X_dict.get("transformer_idx")
                if model is not None and x_data is not None:
                    model.eval()
                    with torch.no_grad():
                        # x_data 为 (day_3d, sid, ind, mcap) 元组
                        x_t, sid_t, ind_t, mcap_t = x_data
                        pred_3d = model(
                            torch.FloatTensor(x_t).to(self.device),
                            torch.LongTensor(sid_t).to(self.device),
                            torch.LongTensor(ind_t).to(self.device),
                            torch.LongTensor(mcap_t).to(self.device)
                        ).cpu().numpy().flatten()
                    preds[name] = pred_3d
                else:
                    preds[name] = np.zeros(len(df))

        rets = df["ret_1d"].dropna().values if "ret_1d" in df.columns else np.zeros(10)
        vols = df["volume"].dropna().values if "volume" in df.columns else np.ones(10)
        regime = self.regime_detector.detect(rets, vols)
        base_w = self.regime_weights.get(regime, self.regime_weights["unknown"])
        final_score = np.zeros(len(df))
        label = df["label"].values if "label" in df.columns else None

        for name, p in preds.items():
            ic = np.corrcoef(p, label)[0,1] if label is not None else 0.02
            risk_scale = self.gating.get_risk_scale(name, ic)
            weight = base_w.get(name, 0.0) * risk_scale
            final_score += weight * p
        return final_score, regime