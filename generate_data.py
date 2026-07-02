import pandas as pd
import numpy as np

def generate_stock_data(
    start_date="2020-01-01",
    end_date="2024-06-30",
    n_stocks=100,
    save_path="data/stock_data.csv"
):
    np.random.seed(42)
    dates = pd.date_range(start=start_date, end=end_date, freq="B")
    stocks = [f"{i:06d}" for i in range(1, n_stocks + 1)]

    data = []
    industries = ["银行", "电子", "医药", "食品饮料", "房地产", "计算机", "汽车", "机械"]
    stock_industry = {s: industries[i % len(industries)] for i, s in enumerate(stocks)}

    for stock in stocks:
        price = np.random.uniform(5, 50)
        base_vol = np.random.uniform(1e6, 5e7)
        base_mcap = np.random.uniform(1e9, 2e11)
        industry = stock_industry[stock]

        for d in dates:
            ret = np.random.normal(0, 0.02)
            price = price * (1 + ret)
            open_price = price * np.random.uniform(0.98, 1.02)
            high = max(open_price, price) * np.random.uniform(1.0, 1.03)
            low = min(open_price, price) * np.random.uniform(0.97, 1.0)
            volume = base_vol * np.random.uniform(0.5, 2.0)
            market_cap = base_mcap * (1 + np.random.normal(0, 0.01))

            data.append([
                d.strftime("%Y-%m-%d"), stock, round(open_price, 2),
                round(high, 2), round(low, 2), round(price, 2),
                int(volume), round(market_cap, 0), industry
            ])

    df = pd.DataFrame(data, columns=[
        "date", "stock", "open", "high", "low", "close", "volume", "market_cap", "industry"
    ])
    df.to_csv(save_path, index=False)
    print(f"模拟数据已生成：{save_path}, 形状: {df.shape}")
    return df

if __name__ == "__main__":
    generate_stock_data()