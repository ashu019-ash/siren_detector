"""Real-time stereo emergency siren detection, motion, and direction pipeline."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import time
from typing import Any, Iterator

import numpy as np

from src.audio_io import load_stereo
from src.buffers import CircularBuffer, FrameQueue
from src.config import HOP_S, SR, WARN_CONF, WARN_CONSEC, WINDOW_S
from src.direction import estimate_direction
from src.model import predict
from src.motion import estimate_motion
from src.preprocessing import preprocess


class EmergencyDetector:
    """Streaming detector combining siren classification, radial motion, and direction."""

    def __init__(
        self,
        warn_conf: float = WARN_CONF,
        warn_consec: int = WARN_CONSEC,
        sr: int = SR,
    ) -> None:
        """Initialize detector and load the model selected in models/best_model.json."""
        self.sr: int = int(sr)
        self.warn_conf: float = float(warn_conf)
        self.warn_consec: int = int(warn_consec)
        self.last: dict[str, Any] = {}

        # Trigger predict() on a dummy window so best_model.json is loaded and warmed up.
        dummy = np.zeros(int(round(WINDOW_S * self.sr)), dtype=np.float32)
        predict(dummy, sr=self.sr)

    def _to_stereo(self, path_or_array: str | Path | np.ndarray) -> np.ndarray:
        """Normalize a file path or NumPy audio array into float32 stereo (2, n)."""
        if isinstance(path_or_array, (str, Path)):
            stereo, _ = load_stereo(path_or_array, target_sr=self.sr)
            return stereo

        arr = np.asarray(path_or_array, dtype=np.float32)
        if arr.ndim == 1:
            return np.ascontiguousarray(np.vstack([arr, arr]), dtype=np.float32)
        if arr.ndim == 2:
            if arr.shape[0] == 2:
                return np.ascontiguousarray(arr, dtype=np.float32)
            if arr.shape[1] == 2:
                return np.ascontiguousarray(arr.T, dtype=np.float32)
            if arr.shape[0] == 1:
                return np.ascontiguousarray(np.vstack([arr[0], arr[0]]), dtype=np.float32)
            if arr.shape[1] == 1:
                mono = arr[:, 0]
                return np.ascontiguousarray(np.vstack([mono, mono]), dtype=np.float32)
            if arr.shape[0] > 2:
                return np.ascontiguousarray(arr[:2], dtype=np.float32)
        raise ValueError(f"Expected 1D or 2-channel audio array, got shape {arr.shape}.")

    def process_stream(
        self,
        path_or_array: str | Path | np.ndarray,
        warn_conf: float | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield one detection dict every HOP_S over a stereo audio file or array."""
        stereo = self._to_stereo(path_or_array)
        win_len = int(round(WINDOW_S * self.sr))
        hop_len = max(1, int(round(HOP_S * self.sr)))
        n_samples = stereo.shape[1]
        if n_samples < win_len:
            return

        queue = FrameQueue()
        for start in range(0, n_samples - hop_len + 1, hop_len):
            # Enqueue (hop_len, 2) frames so CircularBuffer channel axis is unambiguous.
            queue.put(stereo[:, start : start + hop_len].T)

        ring = CircularBuffer(capacity=win_len, channels=2, dtype=np.float32)
        siren_windows: deque[np.ndarray] = deque(maxlen=8)
        consec_siren = 0
        samples_seen = 0
        thresh = self.warn_conf if warn_conf is None else float(warn_conf)

        while not queue.empty():
            chunk = queue.get()
            ring.push(chunk)
            samples_seen += chunk.shape[0]
            if not ring.is_full():
                continue

            t0 = time.perf_counter()
            win_stereo = ring.get_latest(win_len).T
            mono = np.mean(win_stereo, axis=0, dtype=np.float32)

            # Preprocess isolates the siren band for motion slope; predict() preprocesses internally.
            proc = preprocess(mono, sr=self.sr)
            pred = predict(mono, sr=self.sr)
            label = str(pred["label"])
            conf = float(pred["confidence"])

            if label == "siren":
                siren_windows.append(proc)
                motion = str(estimate_motion(list(siren_windows), self.sr, HOP_S)["motion"])
                consec_siren = consec_siren + 1 if conf > thresh else 0
            else:
                # Reset consecutive tracking on traffic so stale siren history does not leak.
                siren_windows.clear()
                motion = "unknown"
                consec_siren = 0

            side = str(estimate_direction(win_stereo, sr=self.sr)["side"])
            warning = bool(
                label == "siren"
                and consec_siren >= self.warn_consec
                and motion == "approaching"
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0

            result: dict[str, Any] = {
                "t": round(samples_seen / float(self.sr), 3),
                "label": label,
                "confidence": conf,
                "motion": motion,
                "side": side,
                "warning": warning,
                "latency_ms": latency_ms,
            }
            self.last = result
            yield result
