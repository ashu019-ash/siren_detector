"""Day 4 tests for scripts/evaluate.py clip checks, synthetic checks, and CSV output."""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate import evaluate_my_clips, evaluate_synthetic, load_test_metrics, write_reports
from scripts.synth import add_noise, generate_siren
from src.config import SEED, SR
from src.pipeline import EmergencyDetector


@pytest.fixture(scope="module")
def detector() -> EmergencyDetector:
    """Share one warmed-up EmergencyDetector across Day 4 tests."""
    return EmergencyDetector()


def test_evaluate_my_clips_prefixes_and_missing_dir(detector: EmergencyDetector, tmp_path: Path) -> None:
    """Verify prefix pass/fail rules for siren_ and traffic_ WAVs and empty dir handling."""
    assert evaluate_my_clips(detector, tmp_path / "missing") == []

    rng = np.random.default_rng(SEED)
    siren = generate_siren(duration=3.0, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    siren_st = np.vstack([add_noise(siren, 10.0, rng=rng), add_noise(siren, 10.0, rng=rng)]).T
    sf.write(str(tmp_path / "siren_sample.wav"), siren_st, SR)

    noise = (0.1 * rng.standard_normal((int(3.0 * SR), 2))).astype(np.float32)
    sf.write(str(tmp_path / "traffic_sample.wav"), noise, SR)

    rows = evaluate_my_clips(detector, tmp_path)
    by_name = {r["filename"]: r for r in rows}
    assert by_name["siren_sample.wav"]["passed"] == "PASS"
    assert by_name["siren_sample.wav"]["siren_windows"] * 2 >= by_name["siren_sample.wav"]["windows"]
    assert by_name["traffic_sample.wav"]["passed"] == "PASS"
    assert by_name["traffic_sample.wav"]["siren_windows"] == 0


def test_synthetic_checks_and_csv_reports(detector: EmergencyDetector, tmp_path: Path) -> None:
    """Verify synthetic motion/direction check outputs and CSV report generation."""
    stats, latencies = evaluate_synthetic(detector, seed=SEED, per_class=2)
    assert stats["motion_total"] == 6.0
    assert stats["direction_total"] == 6.0
    assert 0.0 <= stats["motion_accuracy"] <= 1.0
    assert stats["direction_accuracy"] == 1.0
    assert len(latencies) > 0

    metrics = load_test_metrics()
    final_csv, clip_csv = write_reports(metrics, [], stats, latencies, reports_dir=tmp_path)
    assert final_csv.exists() and clip_csv.exists()

    with final_csv.open("r", encoding="utf-8") as fh:
        final_rows = list(csv.DictReader(fh))
    keys = {(r["section"], r["metric"]) for r in final_rows}
    assert ("test_fold", "f1") in keys
    assert ("latency", "p95_ms") in keys
    with clip_csv.open("r", encoding="utf-8") as fh:
        assert list(csv.DictReader(fh)) == []
