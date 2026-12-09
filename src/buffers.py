"""Audio frame queue and fixed-capacity circular buffer data structures."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class FrameQueue:
    """FIFO queue for audio frames backed by ``collections.deque``."""

    def __init__(self) -> None:
        self._queue: deque[np.ndarray] = deque()

    def put(self, frame: np.ndarray) -> None:
        """Enqueue a frame at the back of the queue."""
        self._queue.append(frame)

    def get(self) -> np.ndarray:
        """Dequeue and return the oldest frame."""
        if not self._queue:
            raise IndexError("Cannot get from an empty FrameQueue.")
        return self._queue.popleft()

    def empty(self) -> bool:
        """Return True when the queue contains no frames."""
        return len(self._queue) == 0

    def __len__(self) -> int:
        return len(self._queue)


class CircularBuffer:
    """Fixed-capacity ring buffer over a NumPy array with modulo wraparound."""

    def __init__(self, capacity: int, channels: int = 1, dtype: Any = np.float64) -> None:
        """Initialize the ring buffer for ``capacity`` samples per channel."""
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}.")
        if channels <= 0:
            raise ValueError(f"Channels must be positive, got {channels}.")

        self._capacity = int(capacity)
        self._channels = int(channels)
        self._buffer = np.zeros((self._capacity, self._channels), dtype=dtype)
        self._write_idx = 0
        self._size = 0

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def channels(self) -> int:
        return self._channels

    @property
    def write_index(self) -> int:
        return self._write_idx

    def _normalize_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Validate and reshape an incoming chunk to ``(n_samples, channels)``."""
        arr = np.asarray(chunk, dtype=self._buffer.dtype)
        if self._channels == 1:
            if arr.ndim == 1:
                return arr.reshape(-1, 1)
            if arr.ndim == 2 and arr.shape[1] == 1:
                return arr
            if arr.ndim == 2 and arr.shape[0] == 1:
                return arr.T
            raise ValueError(f"Expected 1-channel chunk, got shape {arr.shape}.")

        if arr.ndim != 2:
            raise ValueError(f"Expected 2D chunk for {self._channels} channels, got {arr.ndim}D.")
        if arr.shape[1] == self._channels:
            return arr
        if arr.shape[0] == self._channels:
            return arr.T
        raise ValueError(f"Chunk shape {arr.shape} is incompatible with {self._channels} channels.")

    def push(self, chunk: np.ndarray) -> None:
        """Append samples, overwriting the oldest samples when full."""
        data = self._normalize_chunk(chunk)
        n_samples = data.shape[0]
        if n_samples == 0:
            return

        # If a single chunk exceeds capacity, only the most recent capacity samples survive.
        if n_samples >= self._capacity:
            self._buffer[:] = data[-self._capacity :]
            self._write_idx = 0
            self._size = self._capacity
            return

        end = self._write_idx + n_samples
        if end <= self._capacity:
            self._buffer[self._write_idx : end] = data
        else:
            first = self._capacity - self._write_idx
            self._buffer[self._write_idx :] = data[:first]
            self._buffer[: n_samples - first] = data[first:]

        self._write_idx = (self._write_idx + n_samples) % self._capacity
        self._size = min(self._capacity, self._size + n_samples)

    def get_latest(self, n: int) -> np.ndarray:
        """Return up to ``n`` most recent samples in chronological order."""
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}.")

        count = min(int(n), self._size)
        if count == 0:
            empty = np.empty((0, self._channels), dtype=self._buffer.dtype)
            return empty[:, 0] if self._channels == 1 else empty

        start = (self._write_idx - count) % self._capacity
        if start + count <= self._capacity:
            out = self._buffer[start : start + count].copy()
        else:
            first = self._capacity - start
            out = np.concatenate(
                (self._buffer[start:], self._buffer[: count - first]),
                axis=0,
            )

        return out[:, 0] if self._channels == 1 else out

    def is_full(self) -> bool:
        """Return True once the buffer holds ``capacity`` samples."""
        return self._size == self._capacity

    def __len__(self) -> int:
        """Return the number of valid samples currently stored."""
        return self._size
