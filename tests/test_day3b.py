"""Day 3b tests for EmergencyDetector.process_chunk and reset (no hardware)."""

from __future__ import annotations

import numpy as np

from scripts.synth import add_noise, generate_siren
from src.config import HOP_S, SEED, SR, WINDOW_S
from src.pipeline import EmergencyDetector


def _make_approaching_siren(duration_s: float = 6.0) -> np.ndarray:
    """Synthesize a stereo (2, n) approaching siren in traffic noise."""
    rng = np.random.default_rng(SEED)
    siren = generate_siren(duration=duration_s, sr=SR, kind="wail", base_hz=850.0, rng=rng)
    ramp = np.linspace(0.15, 1.0, siren.size, dtype=np.float32)
    approaching = siren * ramp

    # Pan clearly left with 0.4 ms ITD so direction consistently reports "left".
    delay = max(1, int(round(0.0004 * SR)))
    left_sig = 0.9 * approaching
    right_sig = np.pad(0.35 * approaching[:-delay], (delay, 0))
    left = add_noise(left_sig, snr_db=6.0, rng=rng)
    right = add_noise(right_sig, snr_db=6.0, rng=rng)
    return np.vstack([left, right]).astype(np.float32)


def test_process_chunk_matches_process_stream() -> None:
    """Feeding HOP_S stereo chunks to process_chunk matches process_stream warnings."""
    stereo = _make_approaching_siren(duration_s=6.0)
    detector = EmergencyDetector()
    stream_results = list(detector.process_stream(stereo))
    assert len(stream_results) > 0
    assert any(r["warning"] for r in stream_results)

    detector.reset()
    hop_len = int(round(HOP_S * SR))
    chunk_results: list[dict] = []
    for start in range(0, stereo.shape[1] - hop_len + 1, hop_len):
        # Input chunk shape matches sounddevice callback: (frames, channels).
        out = detector.process_chunk(stereo[:, start : start + hop_len].T)
        if out is not None:
            chunk_results.append(out)

    assert len(chunk_results) == len(stream_results)
    for stream_r, chunk_r in zip(stream_results, chunk_results):
        assert chunk_r["t"] == stream_r["t"]
        assert chunk_r["label"] == stream_r["label"]
        assert np.isclose(chunk_r["confidence"], stream_r["confidence"], atol=1e-5)
        assert chunk_r["motion"] == stream_r["motion"]
        assert chunk_r["side"] == stream_r["side"]
        assert chunk_r["warning"] == stream_r["warning"]


def test_process_chunk_mono_and_sub_hop() -> None:
    """Mono (n,) and (n, 1) chunks work and emit results every HOP_S once full."""
    stereo = _make_approaching_siren(duration_s=4.0)
    mono = np.mean(stereo, axis=0, dtype=np.float32)
    detector = EmergencyDetector()

    hop_len = int(round(HOP_S * SR))
    half_hop = hop_len // 2
    results: list[dict] = []
    for start in range(0, mono.size - half_hop + 1, half_hop):
        res = detector.process_chunk(mono[start : start + half_hop])
        if res is not None:
            results.append(res)

    assert len(results) >= 4
    assert all(r["side"] == "center" for r in results)
    assert any(r["label"] == "siren" for r in results)

    # Also verify 2D single-channel (n, 1) input works cleanly after reset.
    detector.reset()
    col_results: list[dict] = []
    for start in range(0, hop_len * 5, hop_len):
        res = detector.process_chunk(mono[start : start + hop_len, None])
        if res is not None:
            col_results.append(res)
    assert len(col_results) == 2
    assert col_results[0]["t"] == round(WINDOW_S, 3)


def test_process_chunk_reset() -> None:
    """reset() clears internal ring buffer, queue, and last result."""
    stereo = _make_approaching_siren(duration_s=3.0)
    detector = EmergencyDetector()
    hop_len = int(round(HOP_S * SR))
    win_hops = int(round(WINDOW_S / HOP_S))

    for idx in range(win_hops):
        res = detector.process_chunk(stereo[:, idx * hop_len : (idx + 1) * hop_len].T)
    assert res is not None
    assert detector.last == res

    detector.reset()
    assert detector.last == {}

    # A single hop after reset must return None until a full WINDOW_S is refilled.
    for idx in range(win_hops - 1):
        assert detector.process_chunk(stereo[:, idx * hop_len : (idx + 1) * hop_len].T) is None
    after_reset = detector.process_chunk(
        stereo[:, (win_hops - 1) * hop_len : win_hops * hop_len].T
    )
    assert after_reset is not None
    assert after_reset["t"] == round(WINDOW_S, 3)
