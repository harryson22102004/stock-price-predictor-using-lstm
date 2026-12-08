"""Historical OHLCV download helpers."""
from __future__ import annotations
import pandas as pd


def fetch_stock_data(ticker: str, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    """Fetch adjusted OHLCV from yfinance and return a clean, sorted dataframe."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("Install yfinance with 'pip install yfinance'") from exc
    if not ticker or interval not in {"1d", "1wk", "1mo"}:
        raise ValueError("ticker is required and interval must be 1d, 1wk or 1mo")
    frame = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=True)
    if frame.empty:
        raise ValueError(f"No data found for ticker: {ticker}")
    frame.columns = [str(c[0] if isinstance(c, tuple) else c).title() for c in frame.columns]
    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"Downloaded data missing columns: {sorted(missing)}")
    frame = frame[required].copy()
    frame.index = pd.to_datetime(frame.index)
    if getattr(frame.index, "tz", None) is not None:
        frame.index = frame.index.tz_localize(None)
    frame = frame[~frame.index.duplicated(keep="last")].sort_index()
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if (frame["Close"] <= 0).any():
        raise ValueError("Close prices must be positive")
    return frame
