"""Chronological sequence preparation with training-only feature scaling."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def engineer_return_features(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    required = {"Open", "High", "Low", "Close", "Volume"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"prices missing required columns: {sorted(missing)}")
    frame = prices.copy().sort_index()
    if frame.index.has_duplicates:
        frame = frame[~frame.index.duplicated(keep="last")]
    close = pd.to_numeric(frame["Close"], errors="coerce")
    if (close.dropna() <= 0).any():
        raise ValueError("close prices must be positive")
    log_return = np.log(close).diff()
    features = pd.DataFrame(index=frame.index)
    features["log_return"] = log_return
    features["momentum_5"] = log_return.rolling(5).sum()
    features["momentum_20"] = log_return.rolling(20).sum()
    features["volatility_5"] = log_return.rolling(5).std()
    features["volatility_20"] = log_return.rolling(20).std()
    features["volume_change"] = np.log1p(frame["Volume"].clip(lower=0)).diff()
    features["intraday_range"] = (frame["High"] - frame["Low"]) / close
    features["overnight_gap"] = np.log(frame["Open"] / close.shift(1))
    target = log_return.shift(-1).rename("next_log_return")
    combined = pd.concat([features, target], axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    return combined[features.columns], combined["next_log_return"]


def build_temporal_dataset(prices: pd.DataFrame, lookback: int = 60,
                           train_fraction: float = 0.70,
                           validation_fraction: float = 0.15) -> dict:
    """Build windows and chronological train/validation/test splits.

    A sample dated t uses features through t and predicts the log return from t to
    the next session. Scaler parameters are fitted only through the final training
    sample's feature date; validation/test values are transformed, never fitted.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("split fractions must be between 0 and 1")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("train_fraction + validation_fraction must be below 1")
    features, target = engineer_return_features(prices)
    if len(features) <= lookback + 20:
        raise ValueError("not enough data for selected lookback and split")
    end_positions = np.arange(lookback - 1, len(features))
    n_samples = len(end_positions)
    n_train = int(n_samples * train_fraction)
    n_val = int(n_samples * validation_fraction)
    n_test = n_samples - n_train - n_val
    if min(n_train, n_val, n_test) < 1:
        raise ValueError("each chronological split must contain at least one sample")

    scaler_fit_end = int(end_positions[n_train - 1])
    scaler = MinMaxScaler()
    scaler.fit(features.iloc[:scaler_fit_end + 1].to_numpy(dtype=float))
    scaled = scaler.transform(features.to_numpy(dtype=float))

    windows = np.stack([scaled[i - lookback + 1:i + 1] for i in end_positions])
    labels = target.iloc[end_positions].to_numpy(dtype=float)
    signal_dates = features.index[end_positions]
    original_locations = prices.index.get_indexer(signal_dates)
    target_dates = prices.index[original_locations + 1]

    train_end = n_train
    val_end = n_train + n_val
    return {
        "X_train": windows[:train_end], "y_train": labels[:train_end],
        "X_val": windows[train_end:val_end], "y_val": labels[train_end:val_end],
        "X_test": windows[val_end:], "y_test": labels[val_end:],
        "signal_dates_train": signal_dates[:train_end],
        "signal_dates_val": signal_dates[train_end:val_end],
        "signal_dates_test": signal_dates[val_end:],
        "target_dates_train": target_dates[:train_end],
        "target_dates_val": target_dates[train_end:val_end],
        "target_dates_test": target_dates[val_end:],
        "scaler": scaler, "feature_names": list(features.columns),
        "lookback": lookback, "scaler_fit_end": features.index[scaler_fit_end],
    }
