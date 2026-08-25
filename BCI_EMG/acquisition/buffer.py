"""
Circular ring buffer for multi-channel EMG streaming.

Each channel has its own deque of fixed maximum length so that appending a
new sample automatically evicts the oldest one – O(1) cost per sample.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import List

import numpy as np


class RingBuffer:
    """Thread-safe circular buffer for multi-channel EMG data.

    Parameters
    ----------
    n_channels : int
        Number of EMG channels.
    capacity : int
        Maximum number of samples stored per channel (window size).
    """

    def __init__(self, n_channels: int, capacity: int) -> None:
        self.n_channels = n_channels
        self.capacity = capacity
        self._buffers: List[deque] = [deque(maxlen=capacity) for _ in range(n_channels)]
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Write side (producer thread)
    # ------------------------------------------------------------------

    def push(self, sample: np.ndarray) -> None:
        """Append one sample (shape ``(n_channels,)``) to the buffer."""
        if sample.shape[0] != self.n_channels:
            raise ValueError(
                f"Expected {self.n_channels} channels, got {sample.shape[0]}"
            )
        with self._lock:
            for ch, value in enumerate(sample):
                self._buffers[ch].append(float(value))

    def push_chunk(self, chunk: np.ndarray) -> None:
        """Append a chunk of shape ``(n_samples, n_channels)``."""
        if chunk.ndim != 2 or chunk.shape[1] != self.n_channels:
            raise ValueError(
                f"Expected chunk shape (n_samples, {self.n_channels}), got {chunk.shape}"
            )
        with self._lock:
            for ch in range(self.n_channels):
                self._buffers[ch].extend(chunk[:, ch].tolist())

    # ------------------------------------------------------------------
    # Read side (consumer thread)
    # ------------------------------------------------------------------

    def read(self) -> np.ndarray:
        """Return current window as array of shape ``(capacity, n_channels)``.

        Channels that have fewer samples than *capacity* are zero-padded at the
        beginning so the returned array always has a consistent shape.
        """
        with self._lock:
            out = np.zeros((self.capacity, self.n_channels), dtype=np.float64)
            for ch, buf in enumerate(self._buffers):
                arr = np.array(buf, dtype=np.float64)
                out[self.capacity - len(arr) :, ch] = arr
        return out

    def is_full(self) -> bool:
        """Return ``True`` when all channels have ``capacity`` samples."""
        with self._lock:
            return all(len(b) == self.capacity for b in self._buffers)

    def clear(self) -> None:
        with self._lock:
            for b in self._buffers:
                b.clear()
