"""Day 1 unit and integration tests for audio I/O, preprocessing, features, synth, and model."""

import sys
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.synth import add_noise, generate_siren
from src.audio_io import load_audio, load_stereo, make_windows
from src.config import SR, WINDOW_S
from src.features import log_mel, mfcc, window_features
from src.model import predict
from src.preprocessing import bandpass, preprocess, spectral_gate


def test_sample_rate_config() -> None:
    """Configured sample rate must be 22050 Hz."""
    assert SR == 22050


def test_load_and_window_shapes(tmp_path) -> None:
    """Verify mono/stereo loading and zero-padded window shape."""
    wav_path = tmp_path / "tone.wav"
    tone = 0.2 * np.sin(2.0 * np.pi * 800.0 * np.arange(int(2.2 * SR)) / SR)
    sf.write(wav_path, tone.astype(np.float32), SR)

    mono, sr_m = load_audio(wav_path)
    stereo, sr_s = load_stereo(wav_path)
    assert sr_m == SR and sr_s == SR
    assert mono.ndim == 1 and mono.dtype == np.float32
    assert stereo.shape == (2, mono.size)
    assert np.allclose(stereo[0], stereo[1])

    wins = make_windows(mono, sr=SR)
    assert wins.shape == (2, int(WINDOW_S * SR))
    assert np.allclose(wins[-1, -100:], 0.0)


def test_no_nan_in_preprocessing_and_features() -> None:
    """Preprocessing and feature extraction produce finite outputs on signal and silence."""
    rng = np.random.default_rng(42)
    siren = generate_siren(WINDOW_S, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    noisy = add_noise(siren, snr_db=5.0, rng=rng)

    for sig in (noisy, np.zeros(int(WINDOW_S * SR), dtype=np.float32)):
        bp = bandpass(sig, sr=SR)
        sg = spectral_gate(sig, sr=SR)
        proc = preprocess(sig, sr=SR)
        assert bp.size == sig.size and sg.size == sig.size and proc.size == sig.size
        assert np.all(np.isfinite(proc))

        mel = log_mel(proc, sr=SR)
        mc = mfcc(proc, sr=SR)
        feat = window_features(proc, sr=SR)
        assert np.all(np.isfinite(mel)) and np.all(np.isfinite(mc))
        assert feat.shape == (80,) and np.all(np.isfinite(feat))


@pytest.mark.parametrize("kind", ["wail", "yelp", "hilo"])
def test_synthetic_siren_peak_in_band(kind: str) -> None:
    """Synthetic sirens must have their dominant spectral peak in 600-1500 Hz."""
    rng = np.random.default_rng(42)
    sig = generate_siren(WINDOW_S, sr=SR, kind=kind, rng=rng)
    freqs = np.fft.rfftfreq(sig.size, d=1.0 / SR)
    mag = np.abs(np.fft.rfft(sig))
    peak_hz = float(freqs[int(np.argmax(mag))])
    assert 600.0 <= peak_hz <= 1500.0


def test_bandpass_preserves_600_to_1500_hz_within_3db() -> None:
    """Bandpass filter must retain 600-1500 Hz energy within 3 dB."""
    t = np.arange(int(WINDOW_S * SR), dtype=np.float32) / float(SR)
    sig = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype(np.float32)
    out = bandpass(sig, sr=SR)
    e_in = float(np.sum(sig**2))
    e_out = float(np.sum(out**2))
    gain_db = 10.0 * np.log10(e_out / e_in)
    assert gain_db >= -3.0


def test_predict_keys_confidence_and_noisy_siren() -> None:
    """predict() returns valid dict and detects a 10 dB SNR synthetic siren."""
    rng = np.random.default_rng(42)
    siren = generate_siren(WINDOW_S, sr=SR, kind="wail", base_hz=900.0, rng=rng)
    noisy = add_noise(siren, snr_db=10.0, rng=rng)
    res = predict(noisy, sr=SR)
    assert set(res.keys()) == {"label", "confidence"}
    assert res["label"] in {"siren", "traffic"}
    assert 0.0 <= float(res["confidence"]) <= 1.0
    assert res["label"] == "siren"
