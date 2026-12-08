"""Optional TensorFlow/Keras LSTM architecture for sequence regression."""
from __future__ import annotations


def build_lstm_model(sequence_length: int = 60, n_features: int = 6,
                     units: tuple[int, ...] = (128, 64),
                     dropout_rate: float = 0.2):
    """Build an LSTM model; TensorFlow is an optional dependency."""
    if sequence_length < 1 or n_features < 1 or not units or any(u < 1 for u in units):
        raise ValueError("sequence_length, n_features and units must be positive")
    if not 0 <= dropout_rate < 1:
        raise ValueError("dropout_rate must be in [0, 1)")
    try:
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
        from tensorflow.keras.regularizers import l2
    except ImportError as exc:
        raise RuntimeError("Install TensorFlow via requirements-ml.txt to train the LSTM") from exc

    model = Sequential()
    for i, width in enumerate(units):
        kwargs = {"return_sequences": i < len(units) - 1,
                  "kernel_regularizer": l2(1e-4)}
        if i == 0:
            kwargs["input_shape"] = (sequence_length, n_features)
        model.add(LSTM(width, **kwargs))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="huber", metrics=["mae"])
    return model
