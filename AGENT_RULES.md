PROJECT: Acoustic detection and direction estimation of approaching
emergency vehicles in noisy urban traffic.

ENVIRONMENT: macOS, Apple Silicon (MacBook Air M5). Everything lives in
this one folder, including the virtual environment at ./.venv. Use
python3. Never write source code inside .venv or outside this folder.
Use only packages already installed; if one is missing, give me the pip
command instead of installing silently. Use pathlib with paths relative
to the project root. CPU only; do not use tensorflow-metal. If Keras
fails to import, skip it, keep the scikit-learn model as default, and
tell me.

STACK ONLY: NumPy, SciPy, Librosa, SoundFile, scikit-learn,
TensorFlow/Keras, Matplotlib, Streamlit, pytest, joblib.

SCOPE: classes = "siren" vs "traffic". Motion = approaching / receding /
unknown. Direction = left / right / center only (not a compass bearing).
No vehicle-type classification.

STRUCTURE: src/{config,audio_io,preprocessing,features,model,motion,
direction,buffers,pipeline}.py, app/streamlit_app.py, scripts/, tests/,
models/, reports/, data/. Max 150 lines per module.

CONFIG (src/config.py): SR=22050, WINDOW_S=2.0, HOP_S=0.5, N_MELS=128,
N_MFCC=40, SEED=42, BAND=(400,3000), WARN_CONF=0.8, WARN_CONSEC=3,
MOTION_DB_PER_S=0.5.

DATA STRUCTURES (must be real, named, and tested): NumPy arrays for
audio and features; FrameQueue (FIFO, collections.deque); CircularBuffer
(NumPy array with write index and modulo wraparound); dictionaries for
all results.

RULES:
1. Give a plan of at most 5 lines, then proceed without waiting.
2. Open only the files named in the current prompt. Do not re-read the
   whole project. Do not add extras or refactor.
3. Type hints, docstrings, short comments explaining WHY.
4. Write pytest tests, run them, paste the real output.
5. Never invent numbers; report only computed metrics.
6. If a step fails twice, use the simpler fallback and tell me.
7. End with: what you built, the run command, known limitations.

DATASET: ESC-50 in data/ESC-50 (not UrbanSound8K). Use the category column in meta/esc50.csv, not class numbers.
