"""Acoustic motion estimation (approaching, receding, or unknown) from window RMS trends."""

from __future__ import annotations

import numpy as np

from src.config import HOP_S, MOTION_DB_PER_S, SR

_MIN_WINDOWS = 4
_RMS_FLOOR = 1e-12


def _window_rms_db(window: np.ndarray) -> float:
    """Compute root-mean-square level in dB for a single audio window."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Audio windows must be non-empty.")
    rms = float(np.sqrt(np.mean(np.square(arr))))
    # Floor prevents log10(0) on digital silence while keeping flat silent trends at 0 slope.
    return float(20.0 * np.log10(max(rms, _RMS_FLOOR)))


def estimate_motion(
    windows: list[np.ndarray],
    sr: int = SR,
    hop_s: float = HOP_S,
) -> dict[str, str | float]:
    """Estimate radial motion from a sequence of consecutive audio windows.

    Computes RMS energy in dB for each window and fits a linear trend over time
    (in seconds) using ``np.polyfit``.

    Args:
        windows: Chronologically ordered list of audio windows.
        sr: Sample rate in Hz (must be positive).
        hop_s: Time step in seconds between consecutive windows.

    Returns:
        Dictionary with keys ``"motion"`` (``"approaching"``, ``"receding"``,
        or ``"unknown"``) and ``"slope"`` (dB per second).
    """
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")
    if hop_s <= 0.0:
        raise ValueError(f"Hop duration must be positive, got {hop_s}.")

    # Short sequences are too noisy for reliable dB/s linear regression.
    if len(windows) < _MIN_WINDOWS:
        return {"motion": "unknown", "slope": 0.0}

    rms_db = np.array([_window_rms_db(w) for w in windows], dtype=np.float64)
    times_s = np.arange(len(windows), dtype=np.float64) * float(hop_s)
    slope = float(np.polyfit(times_s, rms_db, 1)[0])

    if slope > MOTION_DB_PER_S:
        motion = "approaching"
    elif slope < -MOTION_DB_PER_S:
        motion = "receding"
    else:
        motion = "unknown"

    return {"motion": motion, "slope": slope}
