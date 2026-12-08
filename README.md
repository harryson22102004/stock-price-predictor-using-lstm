# Stock Price Forecasting — LSTM and Leakage-Aware Evaluation

A time-series forecasting project with an optional TensorFlow/Keras LSTM, technical-feature preprocessing, chronological dataset construction and a separate evaluation path for next-session returns and simple directional strategies.

> **Research integrity:** The repository's earlier README advertised "85% prediction accuracy" without defining the metric or linking a reproducible evaluation. That number has been removed. No predictive edge or backtest result is claimed until reproduced using the documented chronological protocol. This is a research and learning project, not investment advice.

## What is included
- yfinance historical OHLCV data ingestion with adjusted prices.
- RSI, MACD, Bollinger Band and volume-derived technical indicators.
- TensorFlow/Keras LSTM model and callback-driven trainer (TensorFlow is an optional dependency).
- Separate research utilities for next-session log-return features.
- Chronological train/validation/test sample construction with the scaler fitted on training observations only.
- Directional forecast metrics and a lag-consistent, transaction-cost-aware toy strategy backtest.
- Tests for temporal splitting, scaler fitting and evaluation arithmetic.

## Quick start: research utilities
Python 3.10+:

    git clone https://github.com/harryson22102004/stock-price-predictor-using-lstm
    cd stock-price-predictor-using-lstm
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    pytest -q

## Optional TensorFlow LSTM
Install the optional deep-learning dependency:

    pip install -r requirements-ml.txt

The existing network architecture is in model.py and the trainer is in trainer.py. Check TensorFlow's platform-specific installation guidance if a wheel is unavailable for your Python/OS combination.

## Data and evaluation
Fetch data with:

    python -m research.run_experiment --ticker SPY --period 5y

The evaluation pipeline:
1. Downloads adjusted OHLCV data.
2. Builds features using only information available at each timestamp.
3. Defines the target as the next-session log return.
4. Splits samples chronologically into train, validation and test.
5. Fits MinMaxScaler only on feature rows available to the training samples.
6. Reports RMSE, MAE and directional accuracy on the untouched test segment.
7. Runs a transparent directional strategy where each prediction is formed before the next-session return, includes a configurable turnover cost and is compared with cash.

## Existing LSTM preprocessing
preprocessor.py retains the earlier close-price sequence workflow for compatibility. Its fit_transform method fits on the dataframe passed to it; do not pass the entire timeline before splitting. For honest validation, use research.temporal.build_temporal_dataset, which performs chronological partitioning and training-only scaler fitting.

## Known limitations
- Yahoo Finance data are provider-supplied and can change or be unavailable; record retrieval time and ticker.
- Technical indicators are not alpha by themselves.
- A close-price forecast can look numerically accurate while producing an unprofitable strategy.
- Directional backtests are simplified, assume next-session execution at an idealized price, and omit slippage, spread, borrow fees, taxes and corporate-event handling beyond adjusted close.
- Do not tune features or thresholds on the final test set.
- A multi-day recursive LSTM forecast would require updating all endogenous features; the Flask endpoint therefore supports one-step forecasts only.

## Structure
    data_fetcher.py
    preprocessor.py
    model.py
    trainer.py
    server.py
    research/
      temporal.py
      evaluation.py
      run_experiment.py
    tests/
