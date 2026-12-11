"""Synthetic end-to-end tests for Day 3 EmergencyDetector pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.synth import add_noise, generate_siren
from src.config import HOP_S, SEED, SR
from src.pipeline import EmergencyDetector


@pytest.fixture(scope="module")
def detector() -> EmergencyDetector:
    """Create one EmergencyDetector instance shared across Day 3 tests."""
    return EmergencyDetector()


def _make_stereo_ramped_siren(
    ramp_start: float,
    ramp_end: float,
    duration_s: float = 6.0,
    seed: int = SEED,
) -> np.ndarray:
    """Build a stereo siren in noise with a linear gain ramp and left channel bias."""
    rng = np.random.default_rng(seed)
    siren = generate_siren(duration=duration_s, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    ramp = np.linspace(ramp_start, ramp_end, siren.size, dtype=np.float32)
    ramped = siren * ramp

    delay = max(1, int(round(0.0004 * SR)))
    left_clean = 0.9 * ramped
    right_clean = np.pad(0.35 * ramped[:-delay], (delay, 0))
    left = add_noise(left_clean, snr_db=6.0, rng=rng)
    right = add_noise(right_clean, snr_db=6.0, rng=rng)
    return np.vstack([left, right]).astype(np.float32)


def test_stream_schema_and_file_loading(detector: EmergencyDetector, tmp_path: Path) -> None:
    """Verify WAV path streaming yields required keys every HOP_S and updates self.last."""
    stereo = _make_stereo_ramped_siren(0.15, 1.0, duration_s=3.0)
    wav_path = tmp_path / "approaching.wav"
    sf.write(str(wav_path), stereo.T, SR)

    results = list(detector.process_stream(wav_path))
    expected_keys = {"t", "label", "confidence", "motion", "side", "warning", "latency_ms"}
    assert len(results) == 3  # 3.0s audio with 2.0s window and 0.5s hop yields t=2.0, 2.5, 3.0
    for idx, row in enumerate(results):
        assert expected_keys.issubset(row.keys())
        assert row["t"] == pytest.approx(2.0 + idx * HOP_S, abs=1e-3)
        assert row["label"] in {"siren", "traffic"}
        assert 0.0 <= row["confidence"] <= 1.0
        assert row["motion"] in {"approaching", "receding", "unknown"}
        assert row["side"] in {"left", "right", "center"}
        assert isinstance(row["warning"], bool)
        assert row["latency_ms"] >= 0.0
    assert detector.last == results[-1]


def test_approaching_siren_raises_warning_and_prints_latency(
    detector: EmergencyDetector,
) -> None:
    """Approaching siren in noise raises warning; prints real average per-window latency."""
    stereo = _make_stereo_ramped_siren(0.15, 1.0, duration_s=6.0)
    results = list(detector.process_stream(stereo))

    avg_latency_ms = float(np.mean([r["latency_ms"] for r in results]))
    print(f"\nAverage latency per window: {avg_latency_ms:.2f} ms")

    warn_rows = [r for r in results if r["warning"]]
    assert len(warn_rows) >= 1
    assert warn_rows[-1]["motion"] == "approaching"
    assert warn_rows[-1]["side"] == "left"


def test_receding_siren_does_not_raise_warning(detector: EmergencyDetector) -> None:
    """Same siren with gain ramp down must not trigger an approaching warning."""
    stereo = _make_stereo_ramped_siren(1.0, 0.15, duration_s=6.0)
    results = list(detector.process_stream(stereo))

    assert len(results) > 0
    assert not any(r["warning"] for r in results)
    assert any(r["motion"] == "receding" for r in results)


def test_pure_noise_never_raises_warning(detector: EmergencyDetector) -> None:
    """Pure stereo white noise must never trigger a warning."""
    rng = np.random.default_rng(SEED + 1)
    n_samples = int(round(6.0 * SR))
    noise = (0.2 * rng.standard_normal((2, n_samples))).astype(np.float32)

    results = list(detector.process_stream(noise))
    assert len(results) > 0
    assert not any(r["warning"] for r in results)
