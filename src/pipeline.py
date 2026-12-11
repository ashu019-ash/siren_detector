"""Real-time stereo emergency siren detection, motion, and direction pipeline."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np

from src.audio_io import load_stereo
from src.buffers import CircularBuffer, FrameQueue
from src.config import HOP_S, MIN_RMS_DB, MODELS_DIR, SIREN_SMOOTH, SR, WARN_CONF, WARN_CONSEC, WINDOW_S
from src.direction import estimate_direction
from src.model import predict
from src.motion import estimate_motion
from src.preprocessing import preprocess


def compute_level_db(mono: np.ndarray) -> float:
    """Compute RMS signal level in dBFS for mono float audio."""
    if mono.size == 0: return -200.0
    rms = float(np.sqrt(np.mean(np.square(mono, dtype=np.float64))))
    return float(20.0 * np.log10(max(rms, 1e-10)))

def load_gate_db() -> float:
    """Read calibrated RMS gate from models/live_calibration.json, or MIN_RMS_DB."""
    cal_path = MODELS_DIR / "live_calibration.json"
    if not cal_path.exists(): return float(MIN_RMS_DB)
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        val = data.get("gate_db", data.get("min_rms_db"))
        return float(val) if val is not None else float(MIN_RMS_DB)
    except (OSError, ValueError, TypeError):
        return float(MIN_RMS_DB)


class EmergencyDetector:
    """Streaming detector combining siren classification, radial motion, and direction."""

    def __init__(self, warn_conf: float = WARN_CONF, warn_consec: int = WARN_CONSEC, sr: int = SR) -> None:
        """Initialize detector and load the model selected in models/best_model.json."""
        self.sr, self.warn_conf, self.warn_consec = int(sr), float(warn_conf), int(warn_consec)
        self.last: dict[str, Any] = {}
        # Trigger predict() on a dummy window so best_model.json is loaded and warmed up.
        predict(np.zeros(int(round(WINDOW_S * self.sr)), dtype=np.float32), sr=self.sr)
        self._win_len, self._hop_len = int(round(WINDOW_S * self.sr)), max(1, int(round(HOP_S * self.sr)))
        self.reset()

    def reset(self) -> None:
        """Clear streaming queues, ring buffer, and consecutive siren history."""
        self._queue: FrameQueue = FrameQueue()
        self._ring = CircularBuffer(capacity=self._win_len, channels=2, dtype=np.float32)
        self._siren_windows: deque[np.ndarray] = deque(maxlen=8)
        self._smooth_hist: deque[bool] = deque(maxlen=SIREN_SMOOTH[1])
        self._consec_siren = self._samples_seen = self._hop_samples = 0
        self.last = {}

    def _to_stereo(self, path_or_array: str | Path | np.ndarray) -> np.ndarray:
        """Normalize a file path or NumPy audio array into float32 stereo (2, n)."""
        if isinstance(path_or_array, (str, Path)):
            stereo, _ = load_stereo(path_or_array, target_sr=self.sr)
            return stereo
        arr = np.asarray(path_or_array, dtype=np.float32)
        if arr.ndim == 1:
            return np.ascontiguousarray(np.vstack([arr, arr]), dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] == 2: return np.ascontiguousarray(arr, dtype=np.float32)
            if arr.shape[1] == 2: return np.ascontiguousarray(arr.T, dtype=np.float32)
            if arr.shape[0] == 1: return np.ascontiguousarray(np.vstack([arr[0], arr[0]]), dtype=np.float32)
            if arr.shape[1] == 1: return np.ascontiguousarray(np.vstack([arr[:, 0], arr[:, 0]]), dtype=np.float32)
            if arr.shape[0] > 2: return np.ascontiguousarray(arr[:2], dtype=np.float32)
        raise ValueError(f"Expected 1D or 2-channel audio array, got shape {arr.shape}.")

    def _chunk_to_stereo_frames(self, chunk: np.ndarray) -> np.ndarray:
        """Convert a (n,) or (n, channels) float32 chunk to (n, 2) stereo frames."""
        arr = np.asarray(chunk, dtype=np.float32)
        if arr.ndim == 1:
            return np.ascontiguousarray(np.column_stack([arr, arr]), dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[1] == 0: raise ValueError("Audio chunk must have at least 1 channel.")
            return np.ascontiguousarray(np.hstack([arr, arr]) if arr.shape[1] == 1 else arr[:, :2], dtype=np.float32)
        raise ValueError(f"Expected (n,) or (n, channels) chunk, got shape {arr.shape}.")

    def _detect_window(self, thresh: float) -> dict[str, Any]:
        """Run classification, motion, and direction on the latest full window."""
        t0 = time.perf_counter()
        win_stereo = self._ring.get_latest(self._win_len).T
        mono = np.mean(win_stereo, axis=0, dtype=np.float32)
        level_db = compute_level_db(mono)
        gated = level_db < load_gate_db()

        if gated:
            # Gate quiet windows to traffic so room noise floor does not trigger false sirens.
            label, conf, motion, self._consec_siren = "traffic", 1.0, "unknown", 0
            self._siren_windows.clear()
        else:
            # Preprocess isolates the siren band for motion slope; predict() preprocesses internally.
            proc, pred = preprocess(mono, sr=self.sr), predict(mono, sr=self.sr)
            label, conf = str(pred["label"]), float(pred["confidence"])
            if label == "siren":
                self._siren_windows.append(proc)
                motion = str(estimate_motion(list(self._siren_windows), self.sr, HOP_S)["motion"])
                self._consec_siren = self._consec_siren + 1 if conf > thresh else 0
            else:
                # Reset consecutive tracking on traffic so stale siren history does not leak.
                self._siren_windows.clear()
                motion, self._consec_siren = "unknown", 0

        self._smooth_hist.append(label == "siren" and conf >= 0.6)
        smoothed_label = "siren" if sum(self._smooth_hist) >= SIREN_SMOOTH[0] else "traffic"
        side = str(estimate_direction(win_stereo, sr=self.sr)["side"])
        warning = False if gated else bool(label == "siren" and self._consec_siren >= self.warn_consec and motion == "approaching")
        self.last = {
            "t": round(self._samples_seen / float(self.sr), 3), "label": label,
            "smoothed_label": smoothed_label, "confidence": conf, "level_db": level_db,
            "motion": motion, "side": side, "warning": warning, "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }
        return self.last

    def process_chunk(self, chunk: np.ndarray, warn_conf: float | None = None) -> dict[str, Any] | None:
        """Push a (n,) or (n, channels) chunk and return a detection dict every HOP_S."""
        frames = self._chunk_to_stereo_frames(chunk)
        if frames.shape[0] == 0: return None
        for start in range(0, frames.shape[0], self._hop_len):
            self._queue.put(frames[start : start + self._hop_len])
        thresh = self.warn_conf if warn_conf is None else float(warn_conf)
        latest: dict[str, Any] | None = None
        while not self._queue.empty():
            item = self._queue.get()
            self._ring.push(item)
            self._samples_seen += item.shape[0]
            self._hop_samples += item.shape[0]
            if self._hop_samples >= self._hop_len:
                self._hop_samples %= self._hop_len
                if self._ring.is_full(): latest = self._detect_window(thresh)
        return latest

    def process_stream(self, path_or_array: str | Path | np.ndarray, warn_conf: float | None = None) -> Iterator[dict[str, Any]]:
        """Yield one detection dict every HOP_S over a stereo audio file or array."""
        stereo = self._to_stereo(path_or_array)
        if stereo.shape[1] < self._win_len: return
        self.reset()
        for start in range(0, stereo.shape[1] - self._hop_len + 1, self._hop_len):
            result = self.process_chunk(stereo[:, start : start + self._hop_len].T, warn_conf=warn_conf)
            if result is not None: yield result
