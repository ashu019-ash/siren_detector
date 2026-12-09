"""Signal preprocessing: bandpass filtering and spectral noise gating."""

import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

from src.config import BAND, SR


def bandpass(
    y: np.ndarray,
    sr: int = SR,
    band: tuple[int, int] = BAND,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase order-4 Butterworth bandpass filter (default 400-3000 Hz)."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    nyq = 0.5 * sr
    low = max(1.0, float(band[0])) / nyq
    high = min(float(band[1]), nyq * 0.99) / nyq
    sos = butter(order, [low, high], btype="bandpass", output="sos")
    # sosfiltfilt requires input longer than padlen; fall back only on tiny arrays.
    min_len = 3 * (2 * sos.shape[0] + 1)
    if arr.size <= min_len:
        return arr.copy()
    filtered = sosfiltfilt(sos, arr)
    return np.nan_to_num(filtered, nan=0.0).astype(np.float32)


def spectral_gate(
    y: np.ndarray,
    sr: int = SR,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> np.ndarray:
    """Subtract noise floor estimated from the quietest 10% of STFT frames."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0 or np.allclose(arr, 0.0):
        return arr.copy()

    stft = librosa.stft(arr, n_fft=n_fft, hop_length=hop_length)
    mag = np.abs(stft)
    phase = np.exp(1j * np.angle(stft))

    frame_energy = np.mean(mag**2, axis=0)
    # Estimate stationary background spectrum from the quietest 10% of frames.
    k = max(1, int(np.ceil(0.10 * frame_energy.size)))
    quiet_idx = np.argsort(frame_energy)[:k]
    noise_floor = np.mean(mag[:, quiet_idx], axis=1, keepdims=True)

    # Floor subtracted magnitudes at zero to prevent negative spectral artifacts.
    gated_mag = np.maximum(mag - noise_floor, 0.0)
    reconstructed = librosa.istft(gated_mag * phase, hop_length=hop_length, length=arr.size)
    return np.nan_to_num(reconstructed, nan=0.0).astype(np.float32)


def preprocess(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Run bandpass filter followed by spectral gating, preserving input length."""
    filtered = bandpass(y, sr=sr)
    return spectral_gate(filtered, sr=sr)
