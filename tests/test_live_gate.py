"""Tests for RMS noise gating, calibration file loading, and siren label smoothing."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest

import scripts.live_mic as live_mic_mod
from scripts.live_mic import save_calibration_from_audio
from scripts.synth import add_noise, generate_siren
from src.config import HOP_S, MIN_RMS_DB, SR
import src.pipeline as pipeline_mod
from src.pipeline import EmergencyDetector, load_gate_db


def test_silent_and_quiet_chunks_never_trigger_siren_or_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Silence and sub-gate audio must always force traffic, conf=1.0, and warning=False."""
    monkeypatch.setattr(pipeline_mod, "MODELS_DIR", tmp_path)
    detector = EmergencyDetector()
    hop_samples = int(round(HOP_S * SR))

    silent_results = [
        r for _ in range(10)
        if (r := detector.process_chunk(np.zeros(hop_samples, dtype=np.float32))) is not None
    ]
    assert silent_results
    for res in silent_results:
        assert res["level_db"] < MIN_RMS_DB
        assert res["label"] == "traffic"
        assert res["smoothed_label"] == "traffic"
        assert res["confidence"] == 1.0
        assert res["warning"] is False

    detector.reset()
    rng = np.random.default_rng(123)
    quiet_siren = 1e-4 * generate_siren(duration=5.0, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    quiet_results = list(detector.process_stream(quiet_siren.astype(np.float32)))
    assert quiet_results
    for res in quiet_results:
        assert res["level_db"] < MIN_RMS_DB
        assert res["label"] == "traffic"
        assert res["smoothed_label"] == "traffic"
        assert res["confidence"] == 1.0
        assert res["warning"] is False


def test_loud_approaching_siren_still_raises_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Loud synthetic approaching siren above the gate must still trigger warning=True."""
    monkeypatch.setattr(pipeline_mod, "MODELS_DIR", tmp_path)
    rng = np.random.default_rng(42)
    siren = generate_siren(duration=6.0, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    ramp = np.linspace(0.2, 1.0, siren.size, dtype=np.float32)
    approaching = add_noise(siren * ramp, snr_db=10.0, rng=rng)
    stereo = np.vstack([approaching, approaching]).astype(np.float32)

    detector = EmergencyDetector()
    results = list(detector.process_stream(stereo))
    assert results
    assert any(r["level_db"] > MIN_RMS_DB and r["label"] == "siren" for r in results)
    assert any(r["smoothed_label"] == "siren" for r in results)
    assert any(r["warning"] is True for r in results)


def test_calibration_file_is_read(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Detector must read models/live_calibration.json and gate signals below it."""
    monkeypatch.setattr(pipeline_mod, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(live_mic_mod, "MODELS_DIR", tmp_path)
    assert load_gate_db() == float(MIN_RMS_DB)

    # Generate constant-level noise and verify save_calibration_from_audio stores median + 8 dB.
    rng = np.random.default_rng(7)
    ambient = (0.005 * rng.standard_normal(int(4.0 * SR))).astype(np.float32)
    cal = save_calibration_from_audio(ambient, sr=SR, margin_db=8.0)
    cal_file = tmp_path / "live_calibration.json"
    assert cal_file.exists()
    assert load_gate_db() == pytest.approx(cal["gate_db"])
    assert cal["gate_db"] == pytest.approx(cal["ambient_median_db"] + 8.0, abs=1e-3)

    # Override gate to -25 dBFS; a -35 dBFS siren must be gated even though -35 > MIN_RMS_DB (-50).
    cal_file.write_text(json.dumps({"gate_db": -25.0}), encoding="utf-8")
    assert load_gate_db() == -25.0

    # Sine amplitude 0.025 has RMS ~ -35.05 dBFS.
    t = np.arange(int(3.0 * SR), dtype=np.float32) / float(SR)
    mid_siren = (0.025 * np.sin(2.0 * np.pi * 800.0 * t)).astype(np.float32)
    detector = EmergencyDetector()
    results = list(detector.process_stream(mid_siren))
    assert results
    for res in results:
        assert MIN_RMS_DB < res["level_db"] < -25.0
        assert res["label"] == "traffic"
        assert res["confidence"] == 1.0
        assert res["warning"] is False


def test_smoothed_label_three_of_four_with_conf_threshold(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """smoothed_label requires 3 of last 4 windows to be siren with confidence >= 0.6."""
    monkeypatch.setattr(pipeline_mod, "MODELS_DIR", tmp_path)
    detector = EmergencyDetector()

    seq = iter([
        {"label": "siren", "confidence": 0.90},
        {"label": "siren", "confidence": 0.85},
        {"label": "traffic", "confidence": 0.90},
        {"label": "siren", "confidence": 0.65},
        {"label": "siren", "confidence": 0.40},  # below 0.6 -> does not count
        {"label": "traffic", "confidence": 0.95},
    ])

    def fake_predict(audio: np.ndarray, sr: int = SR) -> dict[str, Any]:
        return next(seq, {"label": "traffic", "confidence": 1.0})

    monkeypatch.setattr(pipeline_mod, "predict", fake_predict)
    t = np.arange(int(4.5 * SR), dtype=np.float32) / float(SR)
    loud = (0.3 * np.sin(2.0 * np.pi * 900.0 * t)).astype(np.float32)
    results = list(detector.process_stream(loud))
    assert [r["smoothed_label"] for r in results] == [
        "traffic",
        "traffic",
        "traffic",
        "siren",
        "traffic",
        "traffic",
    ]
