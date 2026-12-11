"""Project configuration constants and relative paths."""

from pathlib import Path

# Project root resolved dynamically so paths remain relative to the repo.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
ESC50_DIR: Path = DATA_DIR / "ESC-50"
ESC50_META: Path = ESC50_DIR / "meta" / "esc50.csv"
ESC50_AUDIO_DIR: Path = ESC50_DIR / "audio"
PROCESSED_DIR: Path = DATA_DIR / "processed"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

SR: int = 22050
WINDOW_S: float = 2.0
HOP_S: float = 0.5
N_MELS: int = 128
N_MFCC: int = 40
SEED: int = 42
BAND: tuple[int, int] = (400, 3000)
WARN_CONF: float = 0.8
WARN_CONSEC: int = 3
MOTION_DB_PER_S: float = 0.5
MIN_RMS_DB: float = -50.0
# Require k of last n windows with >= 0.6 confidence to stabilize live labels.
SIREN_SMOOTH: tuple[int, int] = (3, 4)

CLASSES: tuple[str, str] = ("traffic", "siren")
SIREN_CATEGORY: str = "siren"
TRAFFIC_CATEGORIES: tuple[str, ...] = ("car_horn", "engine", "train", "helicopter")

TRAIN_FOLDS: tuple[int, ...] = (1, 2, 3)
VAL_FOLDS: tuple[int, ...] = (4,)
TEST_FOLDS: tuple[int, ...] = (5,)
N_SYNTH_SIREN_TRAIN: int = 300
