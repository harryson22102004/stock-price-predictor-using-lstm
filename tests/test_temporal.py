import numpy as np
import pandas as pd
import pytest
from research.temporal import engineer_return_features, build_temporal_dataset
from research.evaluation import forecast_metrics, backtest_directional_strategy


def make_prices(n=500):
    rng = np.random.default_rng(9)
    returns = rng.normal(0.0002, 0.01, n)
    close = 100 * np.exp(np.cumsum(returns))
    index = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({
        "Open": close * (1 + rng.normal(0, 0.002, n)),
        "High": close * 1.01,
        "Low": close * 0.99,
        "Close": close,
        "Volume": rng.integers(100_000, 1_000_000, n),
    }, index=index)


def test_engineered_features_and_targets_are_finite():
    x, y = engineer_return_features(make_prices())
    assert len(x) == len(y)
    assert np.isfinite(x.to_numpy()).all()
    assert np.isfinite(y.to_numpy()).all()


def test_temporal_dataset_is_chronological_and_shapes_align():
    prices = make_prices()
    data = build_temporal_dataset(prices, lookback=30)
    assert data["X_train"].shape[1:] == (30, len(data["feature_names"]))
    assert len(data["X_train"]) == len(data["y_train"])
    assert data["signal_dates_train"][-1] < data["signal_dates_val"][0]
    assert data["signal_dates_val"][-1] < data["signal_dates_test"][0]
    assert data["target_dates_test"][-1] <= prices.index[-1]


def test_scaler_is_fitted_only_through_training_signal_date():
    prices = make_prices()
    data = build_temporal_dataset(prices, lookback=25)
    train_end = data["scaler_fit_end"]
    x, _ = engineer_return_features(prices)
    expected_max = x.loc[:train_end].max().to_numpy()
    assert np.allclose(data["scaler"].data_max_, expected_max)


def test_forecast_metrics_and_strategy_metrics():
    y = np.array([0.01, -0.02, 0.015, -0.005])
    p = np.array([0.02, -0.01, 0.01, 0.002])
    assert forecast_metrics(y, p)["rmse"] > 0
    result = backtest_directional_strategy(y, p, transaction_cost_bps=1)
    assert result["observations"] == 4
    assert np.isfinite(result["total_return"])


def test_strategy_rejects_mismatched_arrays():
    with pytest.raises(ValueError):
        backtest_directional_strategy([0.1], [0.1, 0.2])
