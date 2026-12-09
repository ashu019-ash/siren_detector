"""Stereo lateral direction estimation (left/right/center only, not a compass bearing)."""

from __future__ import annotations

import numpy as np

from src.config import SR

_RMS_FLOOR = 1e-12
_SILENCE_RMS = 1e-9
_MAX_ITD_MS = 1.0
_ILD_THRESH_DB = 1.5
_ITD_THRESH_MS = 0.1
_ILD_NORM_DB = 12.0


def _compute_ild_db(left: np.ndarray, right: np.ndarray) -> float:
    """Compute Interaural Level Difference in dB (positive = left louder)."""
    rms_left = float(np.sqrt(np.mean(np.square(left))))
    rms_right = float(np.sqrt(np.mean(np.square(right))))
    return float(20.0 * np.log10(max(rms_left, _RMS_FLOOR) / max(rms_right, _RMS_FLOOR)))


def _compute_itd_ms(left: np.ndarray, right: np.ndarray, sr: int) -> float:
    """Compute Interaural Time Difference via GCC-PHAT, limited to +/-1 ms.

    Positive values indicate the left channel leads the right channel
    (source on the left); negative values indicate the right channel leads.
    """
    n_samples = left.shape[0]
    n_fft = 1 << (2 * n_samples - 1).bit_length()

    spec_l = np.fft.rfft(left, n=n_fft)
    spec_r = np.fft.rfft(right, n=n_fft)
    # R * conj(L) places positive lag where right is delayed relative to left.
    cross = spec_r * np.conj(spec_l)
    mag = np.abs(cross)
    peak_mag = float(np.max(mag))
    if peak_mag < _RMS_FLOOR:
        return 0.0

    # Relative spectral floor suppresses numerical leakage on narrowband signals.
    denom = np.maximum(mag, max(_RMS_FLOOR, 1e-6 * peak_mag))
    gcc = np.fft.irfft(cross / denom, n=n_fft)

    max_lag = max(1, int(np.ceil((_MAX_ITD_MS / 1000.0) * sr)))
    window = np.concatenate((gcc[-max_lag:], gcc[: max_lag + 1]))
    if float(np.max(np.abs(window))) < _RMS_FLOOR:
        return 0.0

    peak_idx = int(np.argmax(window))
    delta = 0.0
    if 0 < peak_idx < window.shape[0] - 1:
        # Parabolic interpolation refines delay beyond the 1/sr sample grid.
        denom_p = window[peak_idx - 1] - 2.0 * window[peak_idx] + window[peak_idx + 1]
        if abs(denom_p) > _RMS_FLOOR:
            delta = float(0.5 * (window[peak_idx - 1] - window[peak_idx + 1]) / denom_p)
            delta = float(np.clip(delta, -0.5, 0.5))

    lag_samples = (peak_idx - max_lag) + delta
    itd_ms = (lag_samples / float(sr)) * 1000.0
    return float(np.clip(itd_ms, -_MAX_ITD_MS, _MAX_ITD_MS))


def _cue_side(value: float, threshold: float) -> str:
    """Map a signed cue (positive = left, negative = right) to a side label."""
    if value > threshold:
        return "left"
    if value < -threshold:
        return "right"
    return "center"


def estimate_direction(stereo: np.ndarray, sr: int = SR) -> dict[str, str | float]:
    """Estimate coarse lateral direction: left/right/center only, not a compass bearing.

    Uses channel RMS ratio for ILD and GCC-PHAT (clamped to +/-1 ms) for ITD.
    Positive ``ild_db`` and ``itd_ms`` indicate left; negative indicate right.
    Conflicting lateral cues fall back to ``"center"`` with low confidence.

    Args:
        stereo: Two-channel audio array with shape ``(2, n)``.
        sr: Sample rate in Hz.

    Returns:
        Dictionary with keys ``"side"`` (``"left"``, ``"right"``, or ``"center"``),
        ``"confidence"`` (0.0 to 1.0), ``"ild_db"``, and ``"itd_ms"``.
    """
    arr = np.asarray(stereo, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != 2 or arr.shape[1] == 0:
        raise ValueError(f"Expected stereo array of shape (2, n) with n > 0, got {arr.shape}.")
    if sr <= 0:
        raise ValueError(f"Sample rate must be positive, got {sr}.")

    left, right = arr[0], arr[1]
    rms_left = float(np.sqrt(np.mean(np.square(left))))
    rms_right = float(np.sqrt(np.mean(np.square(right))))
    if rms_left < _SILENCE_RMS and rms_right < _SILENCE_RMS:
        return {"side": "center", "confidence": 0.0, "ild_db": 0.0, "itd_ms": 0.0}

    ild_db = _compute_ild_db(left, right)
    itd_ms = _compute_itd_ms(left, right, sr)

    ild_side = _cue_side(ild_db, _ILD_THRESH_DB)
    itd_side = _cue_side(itd_ms, _ITD_THRESH_MS)

    ild_strength = min(abs(ild_db) / _ILD_NORM_DB, 1.0)
    itd_strength = min(abs(itd_ms) / _MAX_ITD_MS, 1.0)

    if ild_side != "center" and ild_side == itd_side:
        side = ild_side
        confidence = min(1.0, 0.70 + 0.15 * ild_strength + 0.15 * itd_strength)
    elif ild_side == "center" and itd_side == "center":
        side = "center"
        asymmetry = max(abs(ild_db) / _ILD_THRESH_DB, abs(itd_ms) / _ITD_THRESH_MS)
        confidence = max(0.60, 1.0 - 0.30 * min(asymmetry, 1.0))
    elif ild_side != "center" and itd_side != "center":
        # Opposite lateral cues conflict; report center with low confidence.
        side = "center"
        confidence = 0.20
    elif ild_side != "center":
        side = ild_side
        confidence = 0.45 + 0.15 * ild_strength
    else:
        side = itd_side
        confidence = 0.45 + 0.15 * itd_strength

    return {
        "side": side,
        "confidence": float(confidence),
        "ild_db": ild_db,
        "itd_ms": itd_ms,
    }
