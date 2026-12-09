"""Acoustic feature extraction: log-mel spectrogram, MFCC, and window summaries."""

import librosa
import numpy as np

from src.config import N_MELS, N_MFCC, SR


def log_mel(y: np.ndarray, sr: int = SR, n_mels: int = N_MELS) -> np.ndarray:
    """Compute log-scaled mel spectrogram of shape (n_mels, frames)."""
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    mel = librosa.feature.melspectrogram(y=arr, sr=sr, n_mels=n_mels)
    # Use a fixed amin floor so silent windows never produce -inf or NaN.
    mel_db = librosa.power_to_db(mel, ref=np.max, amin=1e-10, top_db=80.0)
    return np.nan_to_num(mel_db, nan=0.0).astype(np.float32)


def mfcc(
    y: np.ndarray,
    sr: int = SR,
    n_mfcc: int = N_MFCC,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Compute MFCC matrix of shape (n_mfcc, frames) from the log-mel spectrogram."""
    mel_db = log_mel(y, sr=sr, n_mels=n_mels)
    coeffs = librosa.feature.mfcc(S=mel_db, sr=sr, n_mfcc=n_mfcc)
    return np.nan_to_num(coeffs, nan=0.0).astype(np.float32)


def window_features(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Extract 80-dim feature vector (mean and std of 40 MFCCs across time)."""
    coeffs = mfcc(y, sr=sr, n_mfcc=N_MFCC, n_mels=N_MELS)
    feat = np.concatenate([np.mean(coeffs, axis=1), np.std(coeffs, axis=1)], axis=0)
    return np.nan_to_num(feat, nan=0.0).astype(np.float32)
