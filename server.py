"""Optional one-step LSTM prediction API.

The TensorFlow model and locally serialized preprocessor are loaded lazily on request
so importing this module does not require model artifacts or TensorFlow.
"""
from __future__ import annotations
from pathlib import Path
import pickle
import numpy as np
from flask import Flask, jsonify, request
from data_fetcher import fetch_stock_data
from preprocessor import StockPreprocessor, FEATURES

app = Flask(__name__)
MODEL_PATH = Path("./models/best_model.keras")
PREPROCESSOR_PATH = Path("./models/preprocessor.pkl")
_cached_model = None
_cached_preprocessor = None


def load_artifacts():
    global _cached_model, _cached_preprocessor
    if _cached_model is not None and _cached_preprocessor is not None:
        return _cached_model, _cached_preprocessor
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError("TensorFlow is required for the prediction endpoint") from exc
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError("Train the model and save models/best_model.keras and models/preprocessor.pkl first")
    _cached_model = load_model(MODEL_PATH)
    with PREPROCESSOR_PATH.open("rb") as handle:
        _cached_preprocessor = pickle.load(handle)
    if not isinstance(_cached_preprocessor, StockPreprocessor):
        raise TypeError("Saved preprocessor is not a StockPreprocessor instance")
    return _cached_model, _cached_preprocessor


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model_artifacts_present": MODEL_PATH.exists() and PREPROCESSOR_PATH.exists()})


@app.get("/predict")
def predict():
    ticker = request.args.get("ticker", "SPY").upper()
    try:
        days = int(request.args.get("days", "1"))
    except ValueError:
        return jsonify({"error": "days must be an integer"}), 400
    if days != 1:
        return jsonify({"error": "Only one-step forecasts are supported; multi-step recursive features are not recomputed."}), 400
    try:
        model, preprocessor = load_artifacts()
        frame = fetch_stock_data(ticker, period="2y")
        frame = preprocessor.add_technical_indicators(frame)
        if len(frame) < preprocessor.sequence_length:
            return jsonify({"error": "Not enough valid rows after indicator warm-up"}), 422
        sequence = preprocessor.scaler.transform(frame[FEATURES].to_numpy(dtype=float)[-preprocessor.sequence_length:])
        scaled_prediction = model.predict(sequence.reshape(1, preprocessor.sequence_length, len(FEATURES)), verbose=0)
        predicted_close = float(preprocessor.inverse_transform_predictions(np.asarray(scaled_prediction).reshape(-1))[0])
        return jsonify({"ticker": ticker, "forecast_horizon_sessions": 1,
                        "last_observed_close": float(frame["Close"].iloc[-1]),
                        "predicted_next_close": predicted_close})
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except (RuntimeError, ValueError, TypeError) as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Prediction request failed")
        return jsonify({"error": "Prediction failed; inspect server logs for details."}), 500


if __name__ == "__main__":
    app.run(port=5000, debug=False)
