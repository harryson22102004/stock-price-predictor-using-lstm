"""Technical indicators and legacy close-price LSTM sequence preprocessing."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from typing import Tuple

FEATURES = ["Close", "Volume", "RSI", "MACD", "BB_Upper", "BB_Lower"]


class StockPreprocessor:
    def __init__(self, sequence_length: int = 60):
        if sequence_length < 2:
            raise ValueError("sequence_length must be at least 2")
        self.sequence_length = sequence_length
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self._fitted = False

    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        required = {"Close", "High", "Low", "Volume"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"dataframe missing columns: {sorted(missing)}")
        frame = df.copy()
        delta = frame["Close"].diff()
        gain = delta.clip(lower=0).rolling(14, min_periods=14).mean()
        loss = (-delta.clip(upper=0)).rolling(14, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        frame["RSI"] = (100 - 100 / (1 + rs)).fillna(50.0)
        ema12 = frame["Close"].ewm(span=12, adjust=False).mean()
        ema26 = frame["Close"].ewm(span=26, adjust=False).mean()
        frame["MACD"] = ema12 - ema26
        frame["MACD_Signal"] = frame["MACD"].ewm(span=9, adjust=False).mean()
        sma20 = frame["Close"].rolling(20, min_periods=20).mean()
        std20 = frame["Close"].rolling(20, min_periods=20).std()
        frame["BB_Upper"] = sma20 + 2 * std20
        frame["BB_Lower"] = sma20 - 2 * std20
        frame["Volume_Change"] = frame["Volume"].pct_change()
        return frame.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES)

    def fit(self, df: pd.DataFrame):
        """Fit scaling on the supplied training dataframe only."""
        missing = set(FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f"dataframe missing feature columns: {sorted(missing)}")
        self.scaler.fit(df[FEATURES].to_numpy(dtype=float))
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Transform using a previously fitted scaler; y is scaled next-row close."""
        if not self._fitted:
            raise RuntimeError("call fit() on training data before transform()")
        missing = set(FEATURES) - set(df.columns)
        if missing:
            raise ValueError(f"dataframe missing feature columns: {sorted(missing)}")
        scaled = self.scaler.transform(df[FEATURES].to_numpy(dtype=float))
        return self._create_sequences(scaled)

    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience for a training-only frame; do not pass train+test together."""
        self.fit(df)
        return self.transform(df)

    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i - self.sequence_length:i])
            y.append(data[i, 0])
        if not X:
            return (np.empty((0, self.sequence_length, data.shape[1])),
                    np.empty((0,), dtype=float))
        return np.asarray(X), np.asarray(y)

    def inverse_transform_predictions(self, predictions: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("fit the scaler before inverse transforming predictions")
        dummy = np.zeros((len(predictions), self.scaler.n_features_in_))
        dummy[:, 0] = np.asarray(predictions).reshape(-1)
        return self.scaler.inverse_transform(dummy)[:, 0]
