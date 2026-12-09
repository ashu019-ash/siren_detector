"""Audio loading and fixed-length windowing utilities."""

from pathlib import Path
import librosa
import numpy as np
import soundfile as sf

from src.config import HOP_S, SR, WINDOW_S


def _resample_if_needed(y: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D or 2D (channels, samples) audio when sample rates differ."""
    if orig_sr == target_sr:
        return y.astype(np.float32, copy=False)
    # librosa handles both 1D and (C, N) along the last axis.
    return librosa.resample(y, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def load_audio(path: str | Path, target_sr: int = SR) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono resampled to target_sr."""
    audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        # Average channels to mono so energy is preserved evenly.
        arr = np.mean(arr, axis=1, dtype=np.float32)
    arr = _resample_if_needed(arr, int(orig_sr), target_sr)
    return np.ascontiguousarray(arr, dtype=np.float32), target_sr


def load_stereo(path: str | Path, target_sr: int = SR) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 stereo (2, n); duplicate mono if 1-channel."""
    audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=True)
    # soundfile returns (samples, channels); transpose to (channels, samples).
    arr = np.asarray(audio.T, dtype=np.float32)
    if arr.shape[0] == 1:
        # Duplicate mono channel so downstream stereo estimators get shape (2, n).
        arr = np.vstack([arr[0], arr[0]])
    elif arr.shape[0] > 2:
        arr = arr[:2]
    arr = _resample_if_needed(arr, int(orig_sr), target_sr)
    return np.ascontiguousarray(arr, dtype=np.float32), target_sr


def make_windows(
    y: np.ndarray,
    sr: int = SR,
    window_s: float = WINDOW_S,
    hop_s: float = HOP_S,
) -> np.ndarray:
    """Slice 1D audio into (n, int(window_s * sr)) windows, zero-padding the last."""
    win_len = int(round(window_s * sr))
    hop_len = max(1, int(round(hop_s * sr)))
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros((0, win_len), dtype=np.float32)

    windows: list[np.ndarray] = []
    start = 0
    while start < arr.size:
        end = start + win_len
        chunk = arr[start:end]
        if chunk.size < win_len:
            chunk = np.pad(chunk, (0, win_len - chunk.size), mode="constant")
        windows.append(chunk)
        # Stop once we have reached or padded past the end to avoid trailing empty frames.
        if end >= arr.size:
            break
        start += hop_len

    return np.stack(windows, axis=0).astype(np.float32)
