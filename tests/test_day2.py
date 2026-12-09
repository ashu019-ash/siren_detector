"""Synthetic unit tests for Day 2 modules: motion, direction, and buffers."""

from __future__ import annotations

import numpy as np
import pytest

from src.buffers import CircularBuffer, FrameQueue
from src.config import HOP_S, MOTION_DB_PER_S, SR
from src.direction import estimate_direction
from src.motion import estimate_motion


def _make_tone(freq_hz: float, duration_s: float, sr: int = SR, amp: float = 0.5) -> np.ndarray:
    """Generate a deterministic synthetic mono sine wave."""
    t = np.arange(int(round(duration_s * sr)), dtype=np.float64) / sr
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


def _make_broadband(duration_s: float, sr: int = SR, seed: int = 42) -> np.ndarray:
    """Generate deterministic white noise for unambiguous GCC-PHAT delay tests."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(int(round(duration_s * sr)))


def _delay_signal(signal: np.ndarray, delay_ms: float, sr: int = SR) -> np.ndarray:
    """Shift a 1D signal in time by ``delay_ms`` using linear fractional interpolation."""
    n = signal.shape[0]
    idx = np.arange(n, dtype=np.float64) - (delay_ms / 1000.0) * sr
    return np.interp(idx, np.arange(n, dtype=np.float64), signal, left=0.0, right=0.0)


# --- Motion tests ---


def test_motion_approaching_ramp_up() -> None:
    base = _make_tone(600.0, 2.0)
    # Increase level by 2 dB per 0.5 s hop (+4 dB/s, well above +MOTION_DB_PER_S).
    gains_db = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    windows = [base * (10.0 ** (g / 20.0)) for g in gains_db]

    result = estimate_motion(windows, SR)
    assert result["motion"] == "approaching"
    assert result["slope"] > MOTION_DB_PER_S
    assert result["slope"] == pytest.approx(2.0 / HOP_S, abs=0.05)


def test_motion_receding_ramp_down() -> None:
    base = _make_tone(600.0, 2.0)
    gains_db = [10.0, 8.0, 6.0, 4.0, 2.0, 0.0]
    windows = [base * (10.0 ** (g / 20.0)) for g in gains_db]

    result = estimate_motion(windows, SR)
    assert result["motion"] == "receding"
    assert result["slope"] < -MOTION_DB_PER_S
    assert result["slope"] == pytest.approx(-2.0 / HOP_S, abs=0.05)


def test_motion_flat_gain_unknown() -> None:
    base = _make_tone(600.0, 2.0)
    windows = [base.copy() for _ in range(5)]

    result = estimate_motion(windows, SR)
    assert result["motion"] == "unknown"
    assert abs(result["slope"]) <= MOTION_DB_PER_S
    assert result["slope"] == pytest.approx(0.0, abs=1e-6)


def test_motion_fewer_than_four_windows_unknown() -> None:
    base = _make_tone(600.0, 2.0)
    windows = [base * (10.0 ** (g / 20.0)) for g in (0.0, 6.0, 12.0)]

    result = estimate_motion(windows, SR)
    assert result["motion"] == "unknown"
    assert result["slope"] == 0.0


# --- Direction tests ---


def test_direction_panned_left_level_and_delay() -> None:
    src = _make_broadband(1.0)
    # Left is louder (2:1 -> ~+6 dB) and arrives 0.5 ms earlier than right.
    left = 1.0 * src
    right = 0.5 * _delay_signal(src, delay_ms=0.5)
    stereo = np.stack([left, right], axis=0)

    result = estimate_direction(stereo, SR)
    assert result["side"] == "left"
    assert result["ild_db"] > 5.0
    assert result["itd_ms"] == pytest.approx(0.5, abs=0.1)
    assert result["confidence"] >= 0.7


def test_direction_panned_right_level_and_delay() -> None:
    src = _make_broadband(1.0)
    # Right is louder (2:1 -> ~-6 dB) and arrives 0.5 ms earlier than left.
    left = 0.5 * _delay_signal(src, delay_ms=0.5)
    right = 1.0 * src
    stereo = np.stack([left, right], axis=0)

    result = estimate_direction(stereo, SR)
    assert result["side"] == "right"
    assert result["ild_db"] < -5.0
    assert result["itd_ms"] == pytest.approx(-0.5, abs=0.1)
    assert result["confidence"] >= 0.7


def test_direction_equal_center() -> None:
    src = _make_broadband(1.0)
    stereo = np.stack([src, src], axis=0)

    result = estimate_direction(stereo, SR)
    assert result["side"] == "center"
    assert result["ild_db"] == pytest.approx(0.0, abs=1e-6)
    assert result["itd_ms"] == pytest.approx(0.0, abs=0.05)


def test_direction_conflicting_cues_center_low_confidence() -> None:
    src = _make_broadband(1.0)
    # Left is much louder (+6 dB), but right arrives 0.5 ms earlier (conflict).
    left = 1.0 * _delay_signal(src, delay_ms=0.5)
    right = 0.5 * src
    stereo = np.stack([left, right], axis=0)

    result = estimate_direction(stereo, SR)
    assert result["side"] == "center"
    assert result["confidence"] < 0.4


# --- Buffer tests ---


def test_frame_queue_fifo_order() -> None:
    queue = FrameQueue()
    assert queue.empty()

    frames = [np.array([i, i + 0.5]) for i in range(4)]
    for frame in frames:
        queue.put(frame)

    assert not queue.empty()
    retrieved = [queue.get() for _ in range(4)]
    assert queue.empty()

    for expected, actual in zip(frames, retrieved):
        assert np.array_equal(actual, expected)

    with pytest.raises(IndexError):
        queue.get()


def test_circular_buffer_wraparound_order_after_overflow() -> None:
    buf = CircularBuffer(capacity=5, channels=1)
    assert not buf.is_full()

    buf.push(np.array([1.0, 2.0, 3.0]))
    assert not buf.is_full()
    assert np.array_equal(buf.get_latest(5), np.array([1.0, 2.0, 3.0]))

    # Overflow capacity=5 across wraparound boundary.
    buf.push(np.array([4.0, 5.0, 6.0, 7.0]))
    assert buf.is_full()
    assert np.array_equal(buf.get_latest(5), np.array([3.0, 4.0, 5.0, 6.0, 7.0]))
    assert np.array_equal(buf.get_latest(3), np.array([5.0, 6.0, 7.0]))

    # Additional push after full overwrites the oldest elements cleanly.
    buf.push(np.array([8.0, 9.0]))
    assert buf.is_full()
    assert np.array_equal(buf.get_latest(5), np.array([5.0, 6.0, 7.0, 8.0, 9.0]))


def test_circular_buffer_multichannel_wraparound() -> None:
    buf = CircularBuffer(capacity=4, channels=2)
    buf.push(np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]))
    buf.push(np.array([[4.0, 40.0], [5.0, 50.0], [6.0, 60.0]]))

    assert buf.is_full()
    expected = np.array([[3.0, 30.0], [4.0, 40.0], [5.0, 50.0], [6.0, 60.0]])
    assert np.array_equal(buf.get_latest(4), expected)
