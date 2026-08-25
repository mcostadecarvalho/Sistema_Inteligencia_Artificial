"""
Motor neuron signal extraction from multi-channel surface EMG.

Provides:
- ``tkeo``             – Teager-Kaiser Energy Operator per channel
- ``rms_envelope``     – RMS envelope using a sliding window
- ``extract_features`` – canonical time-domain feature vector per window
- ``MUAPDecomposer``   – optional FastICA-based motor-unit decomposition
"""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy.signal import butter, sosfiltfilt  # type: ignore


# ---------------------------------------------------------------------------
# TKEO – Teager-Kaiser Energy Operator
# ---------------------------------------------------------------------------


def tkeo(signal: np.ndarray) -> np.ndarray:
    """Compute the Teager-Kaiser Energy Operator along the last axis.

    For a 1-D signal x[n]:  TKEO[n] = x[n]² - x[n-1]·x[n+1]

    Parameters
    ----------
    signal : np.ndarray
        Shape ``(n_samples,)`` or ``(n_samples, n_channels)``.

    Returns
    -------
    np.ndarray
        Same shape as *signal*.  First and last samples are set to zero.
    """
    out = np.zeros_like(signal)
    if signal.ndim == 1:
        out[1:-1] = signal[1:-1] ** 2 - signal[:-2] * signal[2:]
    else:
        out[1:-1, :] = signal[1:-1, :] ** 2 - signal[:-2, :] * signal[2:, :]
    return out


def smooth_tkeo(signal: np.ndarray, sample_rate: int, cutoff_hz: float = 10.0) -> np.ndarray:
    """TKEO followed by a low-pass envelope smoother.

    Parameters
    ----------
    signal : np.ndarray
        Shape ``(n_samples,)`` or ``(n_samples, n_channels)``.
    sample_rate : int
        Sample rate in Hz.
    cutoff_hz : float
        Cut-off frequency of the smoothing low-pass filter.

    Returns
    -------
    np.ndarray
        Non-negative instantaneous energy estimate, same shape as *signal*.
    """
    energy = tkeo(signal)
    np.abs(energy, out=energy)
    sos = butter(2, cutoff_hz / (sample_rate / 2.0), btype="low", output="sos")
    if signal.ndim == 1:
        energy = sosfiltfilt(sos, energy)
    else:
        for ch in range(energy.shape[1]):
            energy[:, ch] = sosfiltfilt(sos, energy[:, ch])
    return energy


# ---------------------------------------------------------------------------
# RMS envelope
# ---------------------------------------------------------------------------


def rms_envelope(signal: np.ndarray, window: int) -> np.ndarray:
    """Compute RMS over a sliding window along axis 0.

    Parameters
    ----------
    signal : np.ndarray
        Shape ``(n_samples,)`` or ``(n_samples, n_channels)``.
    window : int
        Number of samples in the RMS window.

    Returns
    -------
    np.ndarray
        Same shape as *signal*.
    """
    sq = signal ** 2
    if signal.ndim == 1:
        kernel = np.ones(window) / window
        return np.sqrt(np.convolve(sq, kernel, mode="same"))
    out = np.zeros_like(signal)
    for ch in range(signal.shape[1]):
        kernel = np.ones(window) / window
        out[:, ch] = np.sqrt(np.convolve(sq[:, ch], kernel, mode="same"))
    return out


# ---------------------------------------------------------------------------
# Time-domain feature vector
# ---------------------------------------------------------------------------


def extract_features(window: np.ndarray) -> np.ndarray:
    """Extract the canonical time-domain EMG feature vector for one window.

    Features computed per channel:
    - **RMS**   – root mean square
    - **MAV**   – mean absolute value
    - **ZC**    – zero-crossing rate (with hysteresis threshold)
    - **SSC**   – slope sign changes
    - **WL**    – waveform length

    Parameters
    ----------
    window : np.ndarray
        Shape ``(n_samples, n_channels)``.

    Returns
    -------
    np.ndarray
        1-D feature vector of length ``5 * n_channels``.
    """
    n_samples, n_channels = window.shape
    features = []
    threshold = 0.01 * np.std(window)  # hysteresis for ZC / SSC

    for ch in range(n_channels):
        x = window[:, ch]

        rms = np.sqrt(np.mean(x ** 2))
        mav = np.mean(np.abs(x))

        # Zero-crossing rate
        diff = x[1:] - x[:-1]
        zc = np.sum(
            (x[:-1] * x[1:] < 0) & (np.abs(diff) >= threshold)
        ) / n_samples

        # Slope sign changes
        slope = np.diff(x)
        ssc = np.sum(
            (slope[:-1] * slope[1:] < 0) & (
                (np.abs(slope[:-1]) >= threshold) | (np.abs(slope[1:]) >= threshold)
            )
        ) / n_samples

        # Waveform length
        wl = np.sum(np.abs(np.diff(x)))

        features.extend([rms, mav, zc, ssc, wl])

    return np.array(features, dtype=np.float64)


# ---------------------------------------------------------------------------
# MUAP decomposition via FastICA
# ---------------------------------------------------------------------------


class MUAPDecomposer:
    """Blind source separation of motor unit action potentials using FastICA.

    This is an optional, offline-first analysis step.  It estimates latent
    independent components that correspond to individual motor unit (MU) trains.

    Parameters
    ----------
    n_components : int
        Number of independent components (estimated MU count).
    max_iter : int
        Maximum number of FastICA iterations.
    """

    def __init__(self, n_components: int = 4, max_iter: int = 500) -> None:
        try:
            from sklearn.decomposition import FastICA  # type: ignore
        except ImportError as exc:
            raise ImportError("scikit-learn is required for MUAPDecomposer.") from exc
        from sklearn.decomposition import FastICA  # type: ignore

        self._ica = FastICA(
            n_components=n_components,
            max_iter=max_iter,
            random_state=42,
            whiten="unit-variance",
        )
        self._fitted = False

    def fit(self, data: np.ndarray) -> "MUAPDecomposer":
        """Fit ICA on a calibration recording.

        Parameters
        ----------
        data : np.ndarray
            Shape ``(n_samples, n_channels)``.
        """
        self._ica.fit(data)
        self._fitted = True
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Project *data* into the estimated motor-unit space.

        Returns
        -------
        np.ndarray
            Shape ``(n_samples, n_components)``.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        return self._ica.transform(data)

    def firing_rates(
        self, sources: np.ndarray, sample_rate: int, threshold_std: float = 2.5
    ) -> Dict[int, float]:
        """Estimate mean firing rate for each source.

        Parameters
        ----------
        sources : np.ndarray
            Shape ``(n_samples, n_components)`` – output of ``transform()``.
        sample_rate : int
        threshold_std : float
            Peak detection threshold as a multiple of the source std.

        Returns
        -------
        dict
            Mapping ``{component_index: firing_rate_hz}``.
        """
        rates = {}
        for i in range(sources.shape[1]):
            src = sources[:, i]
            thr = threshold_std * src.std()
            # Simple threshold crossing detection
            above = src > thr
            crossings = np.where(np.diff(above.astype(int)) == 1)[0]
            if len(crossings) > 1:
                intervals = np.diff(crossings) / sample_rate
                rates[i] = 1.0 / intervals.mean()
            else:
                rates[i] = 0.0
        return rates
