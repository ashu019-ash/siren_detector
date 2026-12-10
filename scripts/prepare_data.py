"""Prepare ESC-50 window features and train-only synthetic siren augmentation."""

import csv
import json
import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.synth import SIREN_KINDS, add_noise, generate_siren
from src.audio_io import load_audio, make_windows
from src.config import (
    ESC50_AUDIO_DIR,
    ESC50_DIR,
    ESC50_META,
    N_SYNTH_SIREN_TRAIN,
    PROCESSED_DIR,
    SEED,
    SIREN_CATEGORY,
    SR,
    TEST_FOLDS,
    TRAFFIC_CATEGORIES,
    TRAIN_FOLDS,
    VAL_FOLDS,
    WINDOW_S,
)
from src.features import window_features
from src.preprocessing import preprocess

# Widen negative ("traffic") class to cover indoor/ambient non-siren sounds
# so quiet-room false positives drop without changing src/config.py.
EXTRA_NEGATIVE_CATEGORIES: tuple[str, ...] = (
    "vacuum_cleaner", "keyboard_typing", "mouse_click", "clock_tick",
    "door_wood_knock", "footsteps", "wind", "rain",
    "breathing", "coughing", "laughing", "crying_baby",
    "clock_alarm", "church_bells", "washing_machine", "airplane",
)
NEGATIVE_CATEGORIES: frozenset[str] = frozenset(TRAFFIC_CATEGORIES) | frozenset(EXTRA_NEGATIVE_CATEGORIES)


def _split_for_fold(fold: int) -> str | None:
    if fold in TRAIN_FOLDS:
        return "train"
    if fold in VAL_FOLDS:
        return "val"
    if fold in TEST_FOLDS:
        return "test"
    return None


def main() -> int:
    """Build and cache X/y split arrays in data/processed/ from ESC-50."""
    if not ESC50_DIR.exists() or not ESC50_META.exists():
        print(f"ERROR: ESC-50 dataset not found at {ESC50_DIR} ({ESC50_META}).")
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits: dict[str, dict[str, list[np.ndarray] | list[int]]] = {
        name: {"X": [], "y": []} for name in ("train", "val", "test")
    }
    train_traffic_raw: list[np.ndarray] = []

    with ESC50_META.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cat = row["category"].strip()
            if cat == SIREN_CATEGORY:
                label = 1
            elif cat in NEGATIVE_CATEGORIES:
                label = 0
            else:
                continue

            split = _split_for_fold(int(row["fold"]))
            if split is None:
                continue

            audio, sr = load_audio(ESC50_AUDIO_DIR / row["filename"], target_sr=SR)
            for win in make_windows(audio, sr=sr):
                if split == "train" and label == 0:
                    train_traffic_raw.append(win)
                feat = window_features(preprocess(win, sr=sr), sr=sr)
                splits[split]["X"].append(feat)
                splits[split]["y"].append(label)

    n_real_train = len(splits["train"]["y"])
    rng = np.random.default_rng(SEED)
    # Add synthetic sirens to TRAIN ONLY; val and test remain strictly real clips.
    for _ in range(N_SYNTH_SIREN_TRAIN):
        kind = str(rng.choice(SIREN_KINDS))
        base_hz = float(rng.uniform(600.0, 1200.0))
        snr_db = float(rng.uniform(0.0, 15.0))
        siren = generate_siren(WINDOW_S, sr=SR, kind=kind, base_hz=base_hz, rng=rng)
        bg = train_traffic_raw[int(rng.integers(0, len(train_traffic_raw)))]
        mixed = add_noise(siren, snr_db=snr_db, noise=bg, rng=rng)
        feat = window_features(preprocess(mixed, sr=SR), sr=SR)
        splits["train"]["X"].append(feat)
        splits["train"]["y"].append(1)

    synth_train = np.array(
        [False] * n_real_train + [True] * N_SYNTH_SIREN_TRAIN, dtype=bool
    )
    np.save(PROCESSED_DIR / "synth_train.npy", synth_train)

    summary: dict[str, dict[str, int]] = {}
    for split, data in splits.items():
        X = np.stack(data["X"], axis=0).astype(np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        np.save(PROCESSED_DIR / f"X_{split}.npy", X)
        np.save(PROCESSED_DIR / f"y_{split}.npy", y)
        n_siren = int(np.sum(y == 1))
        n_traffic = int(np.sum(y == 0))
        summary[split] = {
            "total": int(len(y)),
            "siren": n_siren,
            "traffic": n_traffic,
            "synthetic_siren": N_SYNTH_SIREN_TRAIN if split == "train" else 0,
            "real_siren": (n_siren - N_SYNTH_SIREN_TRAIN) if split == "train" else n_siren,
        }

    (PROCESSED_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Prepared ESC-50 splits:", json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
