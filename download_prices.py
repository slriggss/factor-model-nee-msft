import yfinance as yf
import pandas as pd

tickers = ["NEE", "MSFT"]
start_date = "2015-01-01"
end_date = "2025-12-31"

raw = yf.download(tickers, start=start_date, end=end_date, auto_adjust=True)
prices = raw["Close"]

print(prices.head())
print(prices.tail())
print(f"\nShape: {prices.shape}")
print(f"\nDate range: {prices.index[0].date()} to {prices.index[-1].date()}")
print(f"\nMissing values:\n{prices.isna().sum()}")

prices.to_csv("adjusted_close_prices.csv")
print("\nSaved to adjusted_close_prices.csv")
