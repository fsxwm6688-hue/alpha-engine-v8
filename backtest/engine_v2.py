import pandas as pd
import numpy as np
from .optimizer import TurnoverConstrainedOptimizer

class BacktestEngineV2:
    def __init__(self, initial_cash=1e6, commission=0.0003, stamp_tax=0.001,
                 slippage_factor=0.002, impact_factor=0.1, max_weight=0.05,
                 rebalance_freq=5, max_turnover=0.3, execution_noise=0.3,
                 fill_prob_factor=0.5):
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.commission = commission
        self.stamp_tax = stamp_tax
        self.slippage_factor = slippage_factor
        self.impact_factor = impact_factor
        self.max_weight = max_weight
        self.rebalance_freq = rebalance_freq
        self.max_turnover = max_turnover
        self.execution_noise = execution_noise
        self.fill_prob_factor = fill_prob_factor
        self.holdings = {}
        self.position_values = {}
        self.prev_weights = None
        self.turnover_optimizer = TurnoverConstrainedOptimizer(max_turnover)

    def _fill_price(self, price, volatility, volume_ratio, is_buy):
        half_spread = price * (0.0005 + volatility * 0.01)
        impact = price * self.impact_factor * (volume_ratio ** 0.6)
        noise = np.random.normal(0, half_spread * self.execution_noise) if self.execution_noise > 0 else 0.0
        if is_buy:
            return price + half_spread + impact + noise
        else:
            return price - half_spread - impact + noise

    def _fill_probability(self, volume_ratio):
        return np.exp(-volume_ratio * self.fill_prob_factor)

    def run(self, df, score_col="score", topk=50, weight_method="equal"):
        df = df.copy()
        if "daily_ret" not in df.columns:
            df["next_close"] = df.groupby("stock")["close"].shift(-1)
            df["daily_ret"] = df["next_close"] / df["close"] - 1

        dates = sorted(df["date"].unique())
        self.cash = self.initial_cash
        self.holdings = {}
        results = []
        prev_selected = set()
        self.prev_weights = None

        for i, date in enumerate(dates):
            day = df[df["date"] == date].copy()
            if len(day) < topk:
                continue
            self._update_mv(day)

            if i % self.rebalance_freq == 0:
                if "is_limit_up" in day.columns:
                    day = day[~day["is_limit_up"]]
                if "is_limit_down" in day.columns:
                    day = day[~day["is_limit_down"]]
                selected = day.nlargest(topk, score_col)["stock"].tolist()
                self._rebalance(selected, day, prev_selected, weight_method)
                prev_selected = set(selected)
            else:
                selected = list(prev_selected)

            daily_ret = self._daily_return(day, selected)
            total_val = self._total_value()
            results.append({
                "date": date,
                "nav": total_val / self.initial_cash,
                "daily_ret": daily_ret,
                "n_holdings": len(self.holdings)
            })
            if i % 50 == 0:
                print(f"  {date} | NAV {total_val/self.initial_cash:.4f}")
        return pd.DataFrame(results)

    def _update_mv(self, day):
        self.position_values = {}
        for stock, shares in self.holdings.items():
            row = day[day["stock"] == stock]
            if not row.empty:
                self.position_values[stock] = shares * row["close"].values[0]

    def _rebalance(self, target_stocks, day, prev_selected, method):
        for s in list(self.holdings.keys()):
            if s not in target_stocks:
                self._sell(s, day)

        scores = day[day["stock"].isin(target_stocks)].set_index("stock")["score"]
        prev_w = np.array([self.prev_weights.get(s, 0) for s in target_stocks]) if self.prev_weights else None
        new_weights = self.turnover_optimizer.allocate(scores.values, prev_w)
        weights = {s: w for s, w in zip(target_stocks, new_weights)}

        total_value = self._total_value()
        for s, w in weights.items():
            target_val = total_value * w * 0.99
            row = day[day["stock"] == s]
            if row.empty:
                continue
            price = row["close"].values[0]
            current_shares = self.holdings.get(s, 0)
            current_val = current_shares * price
            diff = target_val - current_val
            if abs(diff) < 100:
                continue

            volume = row.get("volume", 0)
            avg_vol = row.get("volume_ma5", volume)
            max_trade_shares = avg_vol * 0.1
            volatility = row.get("volatility_20", 0.02)

            if diff > 0:
                if row.get("is_limit_up", False):
                    continue
                shares = min(diff / price, max_trade_shares)
                vol_ratio = shares / (avg_vol + 1e-8)
                if np.random.random() > self._fill_probability(vol_ratio):
                    continue
                fill_price = self._fill_price(price, volatility, vol_ratio, is_buy=True)
                gross = fill_price * shares
                comm = gross * self.commission
                total_cost = gross + comm
                if total_cost <= self.cash:
                    self.holdings[s] = current_shares + shares
                    self.cash -= total_cost
            else:
                shares = min(abs(diff) / price, current_shares, max_trade_shares)
                if shares <= 0:
                    continue
                vol_ratio = shares / (avg_vol + 1e-8)
                if np.random.random() > self._fill_probability(vol_ratio):
                    continue
                fill_price = self._fill_price(price, volatility, vol_ratio, is_buy=False)
                gross = fill_price * shares
                comm = gross * self.commission
                tax = gross * self.stamp_tax
                proceeds = gross - comm - tax
                self.holdings[s] = current_shares - shares
                self.cash += proceeds
                if self.holdings[s] <= 0:
                    del self.holdings[s]
        self.prev_weights = weights

    def _sell(self, stock, day):
        if stock not in self.holdings:
            return
        row = day[day["stock"] == stock]
        if row.empty:
            return
        price = row["close"].values[0]
        shares = self.holdings[stock]
        avg_vol = row.get("volume_ma5", row.get("volume", 0))
        volatility = row.get("volatility_20", 0.02)
        vol_ratio = shares / (avg_vol + 1e-8)
        fill_price = self._fill_price(price, volatility, vol_ratio, is_buy=False)
        gross = fill_price * shares
        comm = gross * self.commission
        tax = gross * self.stamp_tax
        self.cash += gross - comm - tax
        del self.holdings[stock]

    def _daily_return(self, day, selected):
        rets = []
        for s in selected:
            row = day[day["stock"] == s]
            if not row.empty and "daily_ret" in row.columns:
                rets.append(row["daily_ret"].values[0])
        return np.mean(rets) if rets else 0.0

    def _total_value(self):
        return self.cash + sum(self.position_values.values())