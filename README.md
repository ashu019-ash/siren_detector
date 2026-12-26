# Emergency Vehicle Siren Detector

Acoustic detection, radial motion tracking (`approaching` / `receding` / `unknown`), and coarse lateral direction estimation (`left` / `right` / `center`) for emergency vehicles in noisy urban traffic.

## Overview

The pipeline operates on sliding 2.0 s audio windows every 0.5 s at 22,050 Hz (`src/config.py`):

- **Classification (`siren` vs `traffic`)**: Band-limited preprocessing (`400–3000 Hz`) and Mel/MFCC feature extraction using the selected `keras_nn` v1 model (`models/best_model.json`, `models/siren_nn.keras`).
- **Motion (`src/motion.py`)**: Tracks RMS energy slope (`dB/s`) across consecutive siren windows (`>= 4` windows, threshold `±0.5 dB/s`).
- **Direction (`src/direction.py`)**: Estimates coarse lateral side (`left`, `right`, or `center`) from stereo Interaural Level Difference (ILD) and GCC-PHAT Interaural Time Difference (ITD).
- **Warning logic (`src/pipeline.py`)**: `EmergencyDetector` raises a warning when `label == "siren"` with confidence `> 0.8` for `>= 3` consecutive windows while `motion == "approaching"`, gated against the calibrated ambient RMS floor (`models/live_calibration.json`).

## macOS Setup (Apple Silicon, CPU-only)

Everything runs inside the project virtual environment `./.venv` using CPU-only TensorFlow (do **not** install `tensorflow-metal`):

```bash
source .venv/bin/activate
```

If setting up a fresh virtual environment from `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate
./.venv/bin/pip install -r requirements.txt
```

## Run Commands

Always pass `tests` to `pytest` (never plain `pytest` at the repository root, because `data/ESC-50/tests` requires `seaborn`):

```bash
# Run the full test suite
./.venv/bin/pytest tests

# Run end-to-end evaluation (metrics, data/my_clips, synthetic checks, latency)
./.venv/bin/python scripts/evaluate.py

# Launch the Streamlit dashboard (upload WAV, record, sample clip, live monitor)
./.venv/bin/streamlit run app/streamlit_app.py

# Calibrate ambient noise gate (10 s) and run live microphone monitoring
python scripts/live_mic.py --calibrate
python scripts/live_mic.py
# Optional device inspection/selection:
python scripts/live_mic.py --list-devices
python scripts/live_mic.py --device <INDEX>
```

## Results

All values below are read directly from [`reports/metrics.json`](file:///Users/mashok/Desktop/siren-detector/reports/metrics.json) and [`reports/final_metrics.csv`](file:///Users/mashok/Desktop/siren-detector/reports/final_metrics.csv).

### Window-Level Classification (`reports/metrics.json`)

| Split / Model | Accuracy | Precision | Recall | F1 | False-Alarm Rate | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Validation — `random_forest` | 0.9357 | 0.7714 | 0.9643 | 0.8571 | 0.0714 | `[[208, 16], [2, 54]]` |
| Validation — `keras_nn` (selected) | 0.9429 | 0.7857 | 0.9821 | 0.8730 | 0.0670 | `[[209, 15], [1, 55]]` |
| Test Fold 5 — `keras_nn` | 0.9571 | 0.8667 | 0.9286 | 0.8966 | 0.0357 | `[[216, 8], [4, 52]]` |

### Synthetic Motion, Direction, and Latency (`reports/final_metrics.csv`, seed `42`)

| Check | Scope | Result |
| --- | --- | --- |
| Synthetic motion | 90 clips (30 approaching, 30 receding, 30 flat) | Overall `0.9889` (approaching `1.0000`, receding `1.0000`, flat `0.9667`) |
| Synthetic direction | 90 clips (30 left, 30 right, 30 center) | Overall `1.0000` (left `1.0000`, right `1.0000`, center `1.0000`) |
| Per-window latency | 1080 evaluated windows | Mean `25.25 ms`, p95 `25.94 ms` |
| Local clips (`data/my_clips/`) | 0 WAV files found | `0 / 0` (see [`reports/clip_results.csv`](file:///Users/mashok/Desktop/siren-detector/reports/clip_results.csv)) |

## Model Experiments (`v1`, `v2`, `v3`)

| Experiment | Traffic Test Windows | Siren Test Windows | Precision | Recall | F1 | False-Alarm Rate | Confusion Matrix `[[TN, FP], [FN, TP]]` | Source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **v1 (final in `models/`)** | 224 | 56 | 0.8667 | 0.9286 | 0.8966 | 0.0357 | `[[216, 8], [4, 52]]` | [`reports/metrics_v1.json`](file:///Users/mashok/Desktop/siren-detector/reports/metrics_v1.json) / [`reports/metrics.json`](file:///Users/mashok/Desktop/siren-detector/reports/metrics.json) |
| **v2 (wider negative class)** | 1120 | 56 | 0.5741 | 0.5536 | 0.5636 | 0.0205 | `[[1097, 23], [25, 31]]` | [`reports/metrics_v2.json`](file:///Users/mashok/Desktop/siren-detector/reports/metrics_v2.json) |
| **v3** | 952 | 56 | 0.8444 | 0.6786 | 0.7525 | 0.0074 | `[[945, 7], [18, 38]]` | Experiment summary |

`v1` was retained as the final model in `models/` because it achieved the highest siren recall (`0.9286`) and F1 (`0.8966`) on the held-out test fold.

## Data Structures

| Data Structure | Backing Implementation | Where Used |
| --- | --- | --- |
| **NumPy array** | `np.ndarray` (`float32` / `float64`) | Audio signals, stereo windows, RMS/GCC-PHAT math, and synthetic clips in [`src/pipeline.py`](file:///Users/mashok/Desktop/siren-detector/src/pipeline.py), [`src/motion.py`](file:///Users/mashok/Desktop/siren-detector/src/motion.py), [`src/direction.py`](file:///Users/mashok/Desktop/siren-detector/src/direction.py), [`src/buffers.py`](file:///Users/mashok/Desktop/siren-detector/src/buffers.py), [`scripts/synth.py`](file:///Users/mashok/Desktop/siren-detector/scripts/synth.py), [`scripts/evaluate.py`](file:///Users/mashok/Desktop/siren-detector/scripts/evaluate.py), and [`app/streamlit_app.py`](file:///Users/mashok/Desktop/siren-detector/app/streamlit_app.py). |
| **FrameQueue** | FIFO queue (`collections.deque`) | Transfers incoming audio chunks without blocking in [`src/buffers.py`](file:///Users/mashok/Desktop/siren-detector/src/buffers.py), [`src/pipeline.py`](file:///Users/mashok/Desktop/siren-detector/src/pipeline.py), [`scripts/live_mic.py`](file:///Users/mashok/Desktop/siren-detector/scripts/live_mic.py), and [`app/streamlit_app.py`](file:///Users/mashok/Desktop/siren-detector/app/streamlit_app.py). |
| **CircularBuffer** | Fixed-capacity `np.ndarray` with write index & modulo wraparound | Maintains the rolling 2.0 s stereo window (`self._ring`) in [`src/buffers.py`](file:///Users/mashok/Desktop/siren-detector/src/buffers.py) and [`src/pipeline.py`](file:///Users/mashok/Desktop/siren-detector/src/pipeline.py). |
| **Dictionary** | Python `dict` | Stores per-window detection payloads, motion/direction outputs, calibration parameters, and JSON/CSV evaluation summaries in [`src/pipeline.py`](file:///Users/mashok/Desktop/siren-detector/src/pipeline.py), [`src/motion.py`](file:///Users/mashok/Desktop/siren-detector/src/motion.py), [`src/direction.py`](file:///Users/mashok/Desktop/siren-detector/src/direction.py), [`scripts/live_mic.py`](file:///Users/mashok/Desktop/siren-detector/scripts/live_mic.py), and [`scripts/evaluate.py`](file:///Users/mashok/Desktop/siren-detector/scripts/evaluate.py). |

## Sources and Licenses (`data/my_clips`)

`data/my_clips/` is not currently present in the workspace (`0` WAV files evaluated in [`reports/clip_results.csv`](file:///Users/mashok/Desktop/siren-detector/reports/clip_results.csv)). Once local `siren_*.wav` or `traffic_*.wav` clips are added to `data/my_clips/`, re-run `./.venv/bin/python scripts/evaluate.py` and record each clip's source and license below:

| Filename | Prefix | Source | License | Notes |
| --- | --- | --- | --- | --- |
| *(none present)* | — | — | — | Add `siren_*.wav` / `traffic_*.wav` to `data/my_clips/` |

## Limitations

- **Left/right direction only**: Outputs coarse lateral side (`left`, `right`, `center`) rather than a 360° compass bearing.
- **Mono laptop microphone**: Built-in laptop microphones provide 1 channel, so live microphone monitoring always reports `center`.
- **Small ESC-50 siren set**: Fold 5 test evaluation contains only 56 siren windows (from ~8 real clips) and 4 traffic categories (`car_horn`, `engine`, `train`, `helicopter`); motion and direction accuracy are measured on synthetic clips.
- **Room-specific loudness gate**: `models/live_calibration.json` reflects the ambient noise floor of the calibrated room (`-44.35 dBFS` gate) and must be recalibrated when changing environments; clips shorter than `3.5 s` cannot accumulate 4 windows to report `approaching` or trigger a warning.

## Future Work

- Support multi-channel external stereo microphones or microphone arrays for real-world directional estimation and bearing resolution.
- Expand training and evaluation with larger, multi-city real-world emergency vehicle and urban traffic recordings.
- Add adaptive background-noise gate tracking and Doppler pitch-shift cues to improve approaching/receding separation in fluctuating traffic.
# siren-detector
