"""Synthetic emergency siren generator and SNR noise mixing helpers."""

import numpy as np

from src.config import SR

SIREN_KINDS: tuple[str, ...] = ("wail", "yelp", "hilo")


def generate_siren(
    duration: float,
    sr: int = SR,
    kind: str = "wail",
    base_hz: float | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Synthesize a wail, yelp, or hi-lo siren with base_hz in [600, 1200] Hz."""
    if kind not in SIREN_KINDS:
        raise ValueError(f"Unknown siren kind '{kind}'; expected one of {SIREN_KINDS}")
    gen = rng if rng is not None else np.random.default_rng()
    f0 = float(gen.uniform(600.0, 1200.0)) if base_hz is None else float(base_hz)
    # Keep upper sweep within [600, 1480] Hz so primary spectral peak stays in 600-1500 Hz.
    f_high = min(1480.0, max(f0 + 120.0, f0 * 1.25))

    n_samples = int(round(duration * sr))
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    if kind == "wail":
        lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * 0.35 * t))
    elif kind == "yelp":
        lfo = 0.5 * (1.0 - np.cos(2.0 * np.pi * 3.0 * t))
    else:
        # Hi-lo alternates cleanly between f0 and f_high without phase jumps.
        lfo = (np.sin(2.0 * np.pi * 1.5 * t) >= 0.0).astype(np.float64)

    inst_freq = f0 + (f_high - f0) * lfo
    phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sr)
    wave = 0.75 * np.sin(phase) + 0.2 * np.sin(2.0 * phase)
    peak = float(np.max(np.abs(wave))) or 1.0
    return (0.8 * wave / peak).astype(np.float32)


def add_noise(
    y: np.ndarray,
    snr_db: float,
    noise: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Mix signal y with white or supplied background noise at a target SNR (dB)."""
    sig = np.asarray(y, dtype=np.float32).reshape(-1)
    gen = rng if rng is not None else np.random.default_rng()
    if noise is None:
        bg = gen.standard_normal(sig.size).astype(np.float32)
    else:
        bg_src = np.asarray(noise, dtype=np.float32).reshape(-1)
        if bg_src.size == 0:
            bg = gen.standard_normal(sig.size).astype(np.float32)
        elif bg_src.size < sig.size:
            reps = int(np.ceil(sig.size / bg_src.size))
            bg = np.tile(bg_src, reps)[: sig.size]
        else:
            max_off = bg_src.size - sig.size
            off = int(gen.integers(0, max_off + 1)) if max_off > 0 else 0
            bg = bg_src[off : off + sig.size]

    sig_rms = float(np.sqrt(np.mean(sig**2)))
    bg_rms = float(np.sqrt(np.mean(bg**2)))
    if sig_rms == 0.0 or bg_rms == 0.0:
        return sig.copy()

    scale = sig_rms / (10.0 ** (snr_db / 20.0) * bg_rms)
    mixed = sig + scale * bg
    # Scale down only if mixture exceeds [-1, 1] so the target SNR stays exact.
    peak = float(np.max(np.abs(mixed)))
    if peak > 1.0:
        mixed = mixed / peak
    return np.nan_to_num(mixed, nan=0.0).astype(np.float32)
