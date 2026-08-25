"""
Real-time causal preprocessing pipeline for multi-channel EMG.

Filters are applied sample-by-sample (or in small chunks) using scipy's
``sosfilt`` with persistent filter state so there is no look-ahead delay.

Components
----------
- Bandpass Butterworth filter  (default 20–500 Hz)
- Notch filter                 (default 50 or 60 Hz)
- Common Average Re-reference  (CAR)
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos  # type: ignore


class EMGPreprocessor:
    """Causal online EMG preprocessing pipeline.

    Parameters
    ----------
    n_channels : int
        Number of EMG channels.
    sample_rate : int
        Hardware sample rate in Hz.
    bandpass_low : float
        Lower cut-off frequency of the bandpass filter in Hz.
    bandpass_high : float
        Upper cut-off frequency of the bandpass filter in Hz.
    notch_freq : float
        Power-line notch frequency in Hz (50 or 60).
    notch_q : float
        Quality factor of the notch filter.
    apply_car : bool
        If ``True``, apply Common Average Reference after filtering.
    bp_order : int
        Order of the Butterworth bandpass filter.
    """

    def __init__(
        self,
        n_channels: int,
        sample_rate: int,
        bandpass_low: float = 20.0,
        bandpass_high: float = 500.0,
        notch_freq: float = 50.0,
        notch_q: float = 30.0,
        apply_car: bool = True,
        bp_order: int = 4,
    ) -> None:
        self.n_channels = n_channels
        self.sample_rate = sample_rate
        self.apply_car = apply_car

        nyq = sample_rate / 2.0

        # --- Bandpass (Butterworth SOS) ---
        bp_sos = butter(
            bp_order,
            [bandpass_low / nyq, min(bandpass_high / nyq, 0.999)],
            btype="band",
            output="sos",
        )
        self._bp_sos = bp_sos
        # Shape: (n_channels, n_sections, 2)
        self._bp_zi = np.array(
            [sosfilt_zi(bp_sos) for _ in range(n_channels)]
        )

        # --- Notch (biquad via TF → SOS) ---
        b_notch, a_notch = iirnotch(notch_freq / nyq, notch_q)
        notch_sos = tf2sos(b_notch, a_notch)
        self._notch_sos = notch_sos
        self._notch_zi = np.array(
            [sosfilt_zi(notch_sos) for _ in range(n_channels)]
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_sample(self, sample: np.ndarray) -> np.ndarray:
        """Filter a single sample ``(n_channels,)`` in-place and return it."""
        out = np.empty(self.n_channels)
        for ch in range(self.n_channels):
            x = np.array([sample[ch]])
            x, self._bp_zi[ch] = sosfilt(self._bp_sos, x, zi=self._bp_zi[ch])
            x, self._notch_zi[ch] = sosfilt(self._notch_sos, x, zi=self._notch_zi[ch])
            out[ch] = x[0]
        if self.apply_car:
            out -= out.mean()
        return out

    def process_chunk(self, chunk: np.ndarray) -> np.ndarray:
        """Filter a chunk of shape ``(n_samples, n_channels)`` and return it.

        The filter state is updated so subsequent calls are causal.
        """
        n_samples = chunk.shape[0]
        out = np.empty_like(chunk)
        for ch in range(self.n_channels):
            x = chunk[:, ch]
            x, self._bp_zi[ch] = sosfilt(self._bp_sos, x, zi=self._bp_zi[ch])
            x, self._notch_zi[ch] = sosfilt(self._notch_sos, x, zi=self._notch_zi[ch])
            out[:, ch] = x
        if self.apply_car:
            # Subtract the mean across channels for each sample
            out -= out.mean(axis=1, keepdims=True)
        return out

    def reset(self) -> None:
        """Reset all filter states to zero."""
        self._bp_zi = np.array(
            [sosfilt_zi(self._bp_sos) for _ in range(self.n_channels)]
        )
        self._notch_zi = np.array(
            [sosfilt_zi(self._notch_sos) for _ in range(self.n_channels)]
        )
