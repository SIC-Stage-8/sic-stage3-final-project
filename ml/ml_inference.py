"""ML posture inference wrapper for ErgoGuard AI.

Automatically loads `ml/ergoguard_model.joblib` when provided by the ML engineer.
Falls back to a temporary mock classifier when the trained model file does not
exist yet so MQTT integration and dashboard development can proceed in parallel.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd

FEATURES = ["pitch", "roll", "accel_mag", "gyro_var"]
MODEL_PATH = Path(__file__).resolve().parent / "ergoguard_model.joblib"

_model = None
_model_loaded = False


def _load_model():
    global _model, _model_loaded
    if not _model_loaded:
        _model_loaded = True
        if MODEL_PATH.exists():
            _model = joblib.load(MODEL_PATH)
    return _model


def _mock_predict(pitch: float, roll: float, accel_mag: float, gyro_var: float) -> Tuple[str, float, str]:
    """Temporary mock predictor before Vincentius exports ergoguard_model.joblib."""
    if gyro_var < 0.03:
        return "Sedentary", 0.91, "mock-v0.1"
    if abs(pitch) > 30.0 or abs(roll) > 20.0:
        return "Membungkuk_Ekstrem", 0.94, "mock-v0.1"
    if abs(pitch) > 15.0 or abs(roll) > 12.0:
        return "Membungkuk_Ringan", 0.87, "mock-v0.1"
    return "Ideal", 0.95, "mock-v0.1"


def predict(pitch: float, roll: float, accel_mag: float, gyro_var: float) -> Tuple[str, float, str]:
    """Return `(label, confidence, model_version)` for 4 posture features."""
    model = _load_model()
    if model is None:
        return _mock_predict(pitch, roll, accel_mag, gyro_var)

    X = pd.DataFrame([[pitch, roll, accel_mag, gyro_var]], columns=FEATURES)
    label = str(model.predict(X)[0])
    if hasattr(model, "predict_proba"):
        conf = float(model.predict_proba(X).max())
    else:
        conf = 1.0
    return label, round(conf, 4), "ml-v1.0"
