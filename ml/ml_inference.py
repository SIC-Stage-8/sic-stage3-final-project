"""ML posture inference wrapper for ErgoGuard AI.

Loads `ml/ergoguard_model.joblib` (Random Forest, 3 posture classes) and combines it
with `SedentaryTracker` (`ml/sedentary.py`) to produce all 4 system classes:
`Ideal`, `Membungkuk_Ringan`, `Membungkuk_Ekstrem`, and `Sedentary`.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd

_ML_DIR = Path(__file__).resolve().parent
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from sedentary import SedentaryTracker  # noqa: E402

FEATURES = ["pitch", "roll", "accel_mag", "gyro_var"]
MODEL_PATH = Path(os.getenv("ERGOGUARD_MODEL", _ML_DIR / "ergoguard_model.joblib"))

_model = None
_model_loaded = False
_tracker = SedentaryTracker()


def _load_model():
    global _model, _model_loaded
    if not _model_loaded:
        _model_loaded = True
        if MODEL_PATH.exists():
            _model = joblib.load(MODEL_PATH)
    return _model


def _mock_predict(pitch: float, roll: float, accel_mag: float, gyro_var: float) -> Tuple[str, float, str]:
    """Fallback predictor if ergoguard_model.joblib is missing."""
    if gyro_var < 0.03:
        return "Sedentary", 0.91, "mock-v0.1"
    if abs(pitch) > 30.0 or abs(roll) > 20.0:
        return "Membungkuk_Ekstrem", 0.94, "mock-v0.1"
    if abs(pitch) > 15.0 or abs(roll) > 12.0:
        return "Membungkuk_Ringan", 0.87, "mock-v0.1"
    return "Ideal", 0.95, "mock-v0.1"


def predict_posture(pitch: float, roll: float, accel_mag: float, gyro_var: float) -> Tuple[str, float]:
    """Return 3-class posture prediction `(label, confidence)` directly from the ML model."""
    model = _load_model()
    if model is None:
        lbl, conf, _ = _mock_predict(pitch, roll, accel_mag, gyro_var)
        return lbl, conf

    X = pd.DataFrame([[pitch, roll, accel_mag, gyro_var]], columns=FEATURES)
    label = str(model.predict(X)[0])
    conf = float(model.predict_proba(X).max()) if hasattr(model, "predict_proba") else 1.0
    return label, round(conf, 4)


def predict(pitch: float, roll: float, accel_mag: float, gyro_var: float) -> Tuple[str, float, str]:
    """Return `(label, confidence, model_version)` across all 4 system classes."""
    model = _load_model()
    if model is None:
        return _mock_predict(pitch, roll, accel_mag, gyro_var)

    posture, conf = predict_posture(pitch, roll, accel_mag, gyro_var)
    final_label = _tracker.update(posture, gyro_var)
    return final_label, conf, "rf-v1.0"


def reset_sedentary() -> None:
    """Reset the internal Sedentary duration tracker."""
    _tracker.reset()
