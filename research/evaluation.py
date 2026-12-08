"""Forecast metrics and a simple next-session directional strategy backtest."""
from __future__ import annotations
import numpy as np


def forecast_metrics(actual, predicted) -> dict:
    y = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("actual and predicted must be equal-length non-empty vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("actual and predicted values must be finite")
    directional = (np.sign(y) == np.sign(p))
    non_zero = np.abs(y) > 1e-12
    return {
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "mae": float(np.mean(np.abs(y - p))),
        "directional_accuracy": float(directional[non_zero].mean()) if non_zero.any() else float("nan"),
        "observations": int(len(y)),
    }


def backtest_directional_strategy(actual_log_returns, predicted_log_returns,
                                  threshold: float = 0.0,
                                  transaction_cost_bps: float = 2.0,
                                  periods_per_year: int = 252) -> dict:
    """Use prediction formed at close t for the next-session return aligned at t.

    The temporal dataset aligns each prediction sample with the following session's
    realised log return. The signal therefore does not use the realised target.
    Positions are {-1,0,+1}; costs apply to absolute position changes.
    """
    y = np.asarray(actual_log_returns, dtype=float)
    p = np.asarray(predicted_log_returns, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("actual and predicted returns must be equal-length non-empty vectors")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("returns and predictions must be finite")
    if threshold < 0 or transaction_cost_bps < 0:
        raise ValueError("threshold and costs cannot be negative")
    positions = np.where(p > threshold, 1.0, np.where(p < -threshold, -1.0, 0.0))
    simple_returns = np.expm1(y)
    turnover = np.abs(np.diff(np.r_[0.0, positions]))
    costs = turnover * transaction_cost_bps * 1e-4
    strategy = positions * simple_returns - costs
    equity = np.cumprod(1 + strategy)
    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1
    std = np.std(strategy, ddof=1) if len(strategy) > 1 else 0.0
    years = len(strategy) / periods_per_year
    cagr = float(equity[-1] ** (1 / years) - 1) if equity[-1] > 0 and years > 0 else float("nan")
    return {
        "total_return": float(equity[-1] - 1),
        "annualized_return": cagr,
        "annualized_volatility": float(std * np.sqrt(periods_per_year)),
        "sharpe": float(np.mean(strategy) / std * np.sqrt(periods_per_year)) if std > 0 else float("nan"),
        "max_drawdown": float(np.min(drawdown)),
        "turnover": float(turnover.sum()),
        "average_exposure": float(np.mean(np.abs(positions))),
        "observations": int(len(strategy)),
        "daily_net_returns": strategy,
    }
