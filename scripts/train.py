"""Train RandomForest + Keras models, pick best on val, and evaluate once on test."""

import csv, json, sys
from pathlib import Path
import joblib, matplotlib, numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.utils.class_weight import compute_class_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import NEGATIVE_CATEGORIES
from scripts.synth import add_noise
from src.audio_io import load_audio, make_windows
from src.config import (
    ESC50_AUDIO_DIR, ESC50_META, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR,
    SEED, SIREN_CATEGORY, SR, TRAIN_FOLDS,
)
from src.features import log_mel, window_features
from src.model import (
    BASELINE_PATH, BEST_META_PATH, KERAS_AVAILABLE, KERAS_PATH,
    build_baseline_model, build_keras_model, clear_model_cache, predict_proba_positive,
)
from src.preprocessing import preprocess


def _eval_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Compute classification metrics and confusion matrix from probabilities."""
    preds = (probs >= 0.5).astype(np.int64)
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y_true, preds, labels=[0, 1]).ravel()]
    far = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "false_alarm_rate": far,
        "counts_per_class": {"traffic": int(tn + fp), "siren": int(fn + tp)},
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _augment_train_noise_mix(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Create SNR 0/5/10 dB noise-mix augmented features from real train clips only."""
    traffic_wins, clip_wins = [], []
    with ESC50_META.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if int(row["fold"]) not in TRAIN_FOLDS:
                continue
            cat = row["category"].strip()
            label = 1 if cat == SIREN_CATEGORY else (0 if cat in NEGATIVE_CATEGORIES else -1)
            if label < 0:
                continue
            y, sr = load_audio(ESC50_AUDIO_DIR / row["filename"], target_sr=SR)
            for w in make_windows(y, sr=sr):
                clip_wins.append((w, label))
                if label == 0:
                    traffic_wins.append(w)

    X_aug, y_aug = [], []
    for w, label in clip_wins:
        snr_db = float(rng.choice([0.0, 5.0, 10.0]))
        bg = traffic_wins[int(rng.integers(0, len(traffic_wins)))]
        mixed = add_noise(w, snr_db=snr_db, noise=bg, rng=rng)
        X_aug.append(window_features(preprocess(mixed, sr=SR), sr=SR))
        y_aug.append(label)
    return np.stack(X_aug, axis=0).astype(np.float32), np.asarray(y_aug, dtype=np.int64)


def _save_plots(cm: list[list[int]]) -> None:
    """Save test confusion matrix and raw vs preprocessed siren comparison."""
    fig, ax = plt.subplots(figsize=(5, 4))
    fig.colorbar(ax.imshow(cm, cmap="Blues"), ax=ax)
    ax.set_xticks([0, 1], labels=["traffic", "siren"])
    ax.set_yticks([0, 1], labels=["traffic", "siren"])
    ax.set(xlabel="Predicted", ylabel="True", title="Test Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i][j]), ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with ESC50_META.open(newline="", encoding="utf-8") as fh:
        siren_file = next(r["filename"] for r in csv.DictReader(fh) if r["category"].strip() == SIREN_CATEGORY)
    raw, sr = load_audio(ESC50_AUDIO_DIR / siren_file, target_sr=SR)
    proc = preprocess(raw, sr=sr)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    t = np.arange(raw.size) / float(sr)
    axes[0, 0].plot(t, raw, linewidth=0.6); axes[0, 0].set_title("Raw Waveform")
    axes[0, 1].plot(t, proc, linewidth=0.6); axes[0, 1].set_title("Preprocessed Waveform (400-3000 Hz + Gate)")
    axes[1, 0].imshow(log_mel(raw, sr=sr), aspect="auto", origin="lower"); axes[1, 0].set_title("Raw Log-Mel")
    axes[1, 1].imshow(log_mel(proc, sr=sr), aspect="auto", origin="lower"); axes[1, 1].set_title("Preprocessed Log-Mel")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "before_after.png", dpi=150)
    plt.close(fig)


def main() -> int:
    """Train baseline and Keras models, select on val, and evaluate once on test."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True); REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    X_train, y_train = np.load(PROCESSED_DIR / "X_train.npy"), np.load(PROCESSED_DIR / "y_train.npy")
    X_val, y_val = np.load(PROCESSED_DIR / "X_val.npy"), np.load(PROCESSED_DIR / "y_val.npy")
    X_test, y_test = np.load(PROCESSED_DIR / "X_test.npy"), np.load(PROCESSED_DIR / "y_test.npy")
    dataset_counts = json.loads((PROCESSED_DIR / "dataset_summary.json").read_text())

    rf = build_baseline_model(seed=SEED)
    rf.fit(X_train, y_train)
    joblib.dump(rf, BASELINE_PATH)
    val_metrics = {"random_forest": _eval_metrics(y_val, predict_proba_positive("random_forest", rf, X_val))}
    models: dict[str, object] = {"random_forest": rf}

    if KERAS_AVAILABLE:
        import tensorflow as tf
        X_aug, y_aug = _augment_train_noise_mix(np.random.default_rng(SEED))
        X_nn, y_nn = np.vstack([X_train, X_aug]), np.concatenate([y_train, y_aug])
        weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_nn)
        nn = build_keras_model(X_nn)
        es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
        nn.fit(
            X_nn, y_nn, validation_data=(X_val, y_val), epochs=20, batch_size=32,
            class_weight={0: float(weights[0]), 1: float(weights[1])}, callbacks=[es], verbose=0,
        )
        nn.save(KERAS_PATH)
        val_metrics["keras_nn"] = _eval_metrics(y_val, predict_proba_positive("keras_nn", nn, X_val))
        models["keras_nn"] = nn
    else:
        print("Keras unavailable; keeping scikit-learn RandomForest as default.")

    # Select on validation only: highest F1 among models meeting false-alarm rate <= 0.05.
    eligible = [k for k in val_metrics if val_metrics[k]["false_alarm_rate"] <= 0.05] or list(val_metrics)
    selected = max(eligible, key=lambda k: (val_metrics[k]["f1"], val_metrics[k]["accuracy"]))
    BEST_META_PATH.write_text(json.dumps({"selected_model": selected, "validation": val_metrics}, indent=2))
    clear_model_cache()
    test_metrics = _eval_metrics(y_test, predict_proba_positive(selected, models[selected], X_test))
    report = {"selected_model": selected, "dataset_counts": dataset_counts, "validation": val_metrics, "test": test_metrics}
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    _save_plots(test_metrics["confusion_matrix"])
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
