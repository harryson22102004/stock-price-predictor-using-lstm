"""Run a leakage-aware Ridge baseline experiment on downloaded OHLCV history."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from data_fetcher import fetch_stock_data
from research.temporal import build_temporal_dataset
from research.evaluation import forecast_metrics, backtest_directional_strategy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--period", default="5y")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--cost-bps", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()

    prices = fetch_stock_data(args.ticker, args.period)
    data = build_temporal_dataset(prices, lookback=args.lookback)
    flatten = lambda x: x.reshape(len(x), -1)
    candidates = [0.1, 1.0, 10.0, 100.0]
    selected_alpha, best_val_rmse = None, float("inf")
    for alpha in candidates:
        model = Ridge(alpha=alpha)
        model.fit(flatten(data["X_train"]), data["y_train"])
        val_prediction = model.predict(flatten(data["X_val"]))
        rmse = forecast_metrics(data["y_val"], val_prediction)["rmse"]
        if rmse < best_val_rmse:
            selected_alpha, best_val_rmse = alpha, rmse

    model = Ridge(alpha=selected_alpha)
    model.fit(flatten(data["X_train"]), data["y_train"])
    prediction = model.predict(flatten(data["X_test"]))
    forecast_result = forecast_metrics(data["y_test"], prediction)
    strategy = backtest_directional_strategy(data["y_test"], prediction,
                                              transaction_cost_bps=args.cost_bps)
    baseline = forecast_metrics(data["y_test"], np.zeros_like(data["y_test"]))
    result = {
        "ticker": args.ticker, "period": args.period, "lookback": args.lookback,
        "train_samples": len(data["y_train"]), "validation_samples": len(data["y_val"]),
        "test_samples": len(data["y_test"]), "scaler_fit_end": str(data["scaler_fit_end"]),
        "ridge_alpha_selected_on_validation": selected_alpha,
        "validation_rmse": best_val_rmse,
        "test_forecast_metrics": forecast_result,
        "zero_return_baseline_metrics": baseline,
        "test_directional_strategy": {k: v for k, v in strategy.items() if k != "daily_net_returns"},
        "note": "Historical holdout results are not evidence of future performance."
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.ticker.lower()}_evaluation.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
