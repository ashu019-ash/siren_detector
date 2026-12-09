"""Model definitions, CPU-only Keras fallback, and inference API."""

import json
import os
from typing import Any
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.config import MODELS_DIR, SEED, SR
from src.features import window_features
from src.preprocessing import preprocess

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

try:
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    KERAS_AVAILABLE = True
except Exception:
    tf = None
    KERAS_AVAILABLE = False

BASELINE_PATH = MODELS_DIR / "baseline.joblib"
KERAS_PATH = MODELS_DIR / "siren_nn.keras"
BEST_META_PATH = MODELS_DIR / "best_model.json"

_MODEL_CACHE: dict[str, Any] = {}


def build_baseline_model(seed: int = SEED) -> RandomForestClassifier:
    """Create the scikit-learn RandomForest baseline classifier."""
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def build_keras_model(X_train: np.ndarray) -> Any:
    """Build CPU-only Keras MLP: Normalization -> Dense64 -> Dropout0.3 -> Dense32 -> sigmoid."""
    if not KERAS_AVAILABLE:
        raise RuntimeError("TensorFlow/Keras is not available.")
    tf.keras.utils.set_random_seed(SEED)
    # Normalization layer keeps feature scaling inside the saved .keras artifact.
    norm = tf.keras.layers.Normalization(axis=-1)
    norm.adapt(np.asarray(X_train, dtype=np.float32))
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_train.shape[1],)),
            norm,
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def predict_proba_positive(model_name: str, model: Any, X: np.ndarray) -> np.ndarray:
    """Return 1D probabilities for class 'siren' (label 1)."""
    X_arr = np.asarray(X, dtype=np.float32)
    if model_name == "keras_nn":
        probs = model.predict(X_arr, verbose=0).reshape(-1)
    else:
        probs = model.predict_proba(X_arr)[:, 1]
    return np.clip(probs, 0.0, 1.0).astype(np.float64)


def clear_model_cache() -> None:
    """Reset cached model so newly trained artifacts are reloaded."""
    _MODEL_CACHE.clear()


def _load_active_model() -> tuple[str, Any]:
    if "active" in _MODEL_CACHE:
        return _MODEL_CACHE["active"]

    chosen = "random_forest"
    if BEST_META_PATH.exists():
        meta = json.loads(BEST_META_PATH.read_text(encoding="utf-8"))
        chosen = meta.get("selected_model", "random_forest")

    if chosen == "keras_nn" and KERAS_AVAILABLE and KERAS_PATH.exists():
        model = tf.keras.models.load_model(KERAS_PATH)
        _MODEL_CACHE["active"] = ("keras_nn", model)
    elif BASELINE_PATH.exists():
        model = joblib.load(BASELINE_PATH)
        _MODEL_CACHE["active"] = ("random_forest", model)
    else:
        raise FileNotFoundError(f"No trained model found in {MODELS_DIR}.")
    return _MODEL_CACHE["active"]


def predict(window: np.ndarray, sr: int = SR) -> dict[str, str | float]:
    """Classify a raw audio window as 'siren' or 'traffic' with confidence in [0, 1]."""
    proc = preprocess(np.asarray(window, dtype=np.float32), sr=sr)
    feat = window_features(proc, sr=sr).reshape(1, -1)
    model_name, model = _load_active_model()
    p_siren = float(predict_proba_positive(model_name, model, feat)[0])
    if p_siren >= 0.5:
        return {"label": "siren", "confidence": p_siren}
    return {"label": "traffic", "confidence": 1.0 - p_siren}
