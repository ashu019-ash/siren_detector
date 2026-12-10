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


DAY1:
PROJECT STATUS:
- DAY 1 DONE (committed). Files: src/{config,audio_io,preprocessing,
  features,model}.py, scripts/{synth,prepare_data,train}.py,
  tests/test_day1.py. Do not modify them unless I ask.

- Models: models/baseline.joblib (RandomForest) and
  models/siren_nn.keras (Keras). Selected on validation: keras_nn.
  Selection is stored in models/best_model.json.
- Real results are in reports/metrics.json. Test fold (ESC-50 fold 5,
  56 siren windows from about 8 clips, 224 traffic windows):
  accuracy 0.9571, precision 0.8667, recall 0.9286, F1 0.8966,
  false-alarm rate 0.0357, confusion matrix [[216, 8], [4, 52]].
- Training used 300 synthetic siren windows (train only). Validation and
  test use real clips only.

- Rule: when quoting results, read reports/metrics.json. Never retrain,
  overwrite models or change the data split without my approval.

- Known limit: "traffic" = car_horn, engine, train, helicopter only.


- DAY 2 DONE (committed): src/motion.py (estimate_motion(windows, sr,
  hop_s=HOP_S)), src/direction.py (estimate_direction(stereo, sr)),
  src/buffers.py (FrameQueue, CircularBuffer), tests/test_day2.py.

  
- DAY 3 DONE (committed): src/pipeline.py (EmergencyDetector with
  process_stream), app/streamlit_app.py, tests/test_day3.py. Average
  latency 26.02 ms per window.
- LIVE MIC DONE (committed): EmergencyDetector.process_chunk and reset,
  scripts/live_mic.py, microphone recording in app/streamlit_app.py,
  tests/test_day3b.py. 26 tests pass.
- Do not modify finished files unless I ask. Do not retrain or overwrite
  models without my explicit approval for that task.

RUN RULES:
- Run tests with: pytest tests (never plain pytest, because
  data/ESC-50/tests needs seaborn).
- Run the dashboard with: ./.venv/bin/streamlit run app/streamlit_app.py
- Run live mic with: python scripts/live_mic.py
- Every new terminal needs: source .venv/bin/activate

KNOWN LIMITS:
- Laptop microphone has 1 channel, so live side is always center.
- Clips under 3.5 s cannot report approaching or raise a warning.
- Mono input always reports center.
- Test siren set is small (about 8 real clips); motion and direction
  tests are synthetic.
  