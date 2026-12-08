"""Training helper for the optional TensorFlow LSTM."""
from __future__ import annotations
from pathlib import Path
from model import build_lstm_model


class Trainer:
    def __init__(self, model_dir: str = "./models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)

    def train(self, X_train, y_train, X_val, y_val, epochs: int = 100,
              batch_size: int = 32):
        try:
            from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        except ImportError as exc:
            raise RuntimeError("Install TensorFlow via requirements-ml.txt to train the LSTM") from exc
        if len(X_train) == 0 or len(X_val) == 0:
            raise ValueError("training and validation arrays must be non-empty")
        model = build_lstm_model(sequence_length=X_train.shape[1],
                                 n_features=X_train.shape[2])
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
            ModelCheckpoint(str(self.model_dir / "best_model.keras"),
                            monitor="val_loss", save_best_only=True),
        ]
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=epochs, batch_size=batch_size,
                            callbacks=callbacks, verbose=1, shuffle=False)
        return model, history
