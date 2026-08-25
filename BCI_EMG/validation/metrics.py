"""
Validation utilities.

- ``offline_replay``    – replay a recorded HDF5 session through the pipeline
- ``LatencyBenchmark``  – parse the CSV latency log and plot statistics
- ``plot_metrics``      – confusion matrix and R² for offline evaluation
"""

from __future__ import annotations

import pathlib
from typing import Optional, Union

import numpy as np


# ---------------------------------------------------------------------------
# Offline replay
# ---------------------------------------------------------------------------


def offline_replay(
    data_path: Union[str, pathlib.Path],
    model_path: Optional[Union[str, pathlib.Path]],
    task: str = "gesture",
    sample_rate: int = 1000,
    window_ms: int = 200,
    overlap_pct: float = 0.5,
    bandpass_low: float = 20.0,
    bandpass_high: float = 500.0,
    notch_freq: float = 50.0,
) -> dict:
    """Replay a recorded session and return metrics.

    Parameters
    ----------
    data_path : path-like
        HDF5 file with ``/emg`` and ``/labels`` or ``/activation`` datasets.
    model_path : path-like or None
        Path to a trained joblib model.  Required for gesture task.
    task : str
        ``"gesture"`` or ``"proportional"``.
    sample_rate, window_ms, overlap_pct, bandpass_low, bandpass_high, notch_freq
        Must match the parameters used during recording.

    Returns
    -------
    dict
        Keys depend on *task*:
        - gesture: ``{"accuracy": float, "confusion_matrix": ndarray}``
        - proportional: ``{"r2": float, "mse": float}``
    """
    import h5py  # type: ignore

    from ..processing.filters import EMGPreprocessor
    from ..processing.features import extract_features

    with h5py.File(data_path, "r") as f:
        emg = f["emg"][:]
        if task == "gesture":
            labels = f["labels"][:]
        else:
            labels = f["activation"][:]

    n_channels = emg.shape[1]
    preprocessor = EMGPreprocessor(
        n_channels=n_channels,
        sample_rate=sample_rate,
        bandpass_low=bandpass_low,
        bandpass_high=bandpass_high,
        notch_freq=notch_freq,
    )

    window_samples = int(window_ms * sample_rate / 1000)
    hop_samples = int(window_samples * (1 - overlap_pct))

    X, y = [], []
    start = 0
    idx = 0
    while start + window_samples <= len(emg):
        raw_w = emg[start : start + window_samples]
        filtered_w = preprocessor.process_chunk(raw_w)
        X.append(extract_features(filtered_w))
        y.append(labels[idx] if idx < len(labels) else labels[-1])
        start += hop_samples
        idx += 1

    X = np.array(X)
    y = np.array(y)

    if model_path:
        import joblib  # type: ignore
        model = joblib.load(model_path)
        y_pred = model.predict(X)
    else:
        # Fallback: return dummy predictions (all zeros)
        y_pred = np.zeros_like(y)

    if task == "gesture":
        from sklearn.metrics import accuracy_score, confusion_matrix  # type: ignore
        cm = confusion_matrix(y, y_pred)
        return {"accuracy": accuracy_score(y, y_pred), "confusion_matrix": cm}
    else:
        from sklearn.metrics import r2_score, mean_squared_error  # type: ignore
        return {
            "r2": r2_score(y, y_pred),
            "mse": mean_squared_error(y, y_pred),
        }


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------


def load_latency_log(log_path: Union[str, pathlib.Path]) -> np.ndarray:
    """Load the CSV latency log produced by the DSP worker.

    Returns
    -------
    np.ndarray
        Array of per-window latency values in milliseconds.
    """
    import pandas as pd  # type: ignore

    df = pd.read_csv(log_path)
    return df["latency_ms"].values


def plot_latency(
    log_path: Union[str, pathlib.Path],
    title: str = "End-to-end latency",
) -> None:
    """Plot latency histogram and time series from the latency log CSV.

    Parameters
    ----------
    log_path : path-like
        Path to the latency CSV file.
    title : str
        Figure title.
    """
    import matplotlib.pyplot as plt  # type: ignore
    import pandas as pd  # type: ignore

    df = pd.read_csv(log_path)
    latency = df["latency_ms"].values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(title)

    axes[0].plot(latency, lw=0.8)
    axes[0].axhline(50, color="red", ls="--", label="50 ms target")
    axes[0].set_xlabel("Window index")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].legend()

    axes[1].hist(latency, bins=50, edgecolor="black")
    axes[1].axvline(50, color="red", ls="--", label="50 ms target")
    axes[1].set_xlabel("Latency (ms)")
    axes[1].set_ylabel("Count")
    axes[1].legend()

    pct = np.percentile(latency, [50, 95, 99])
    print(
        f"Latency – median: {pct[0]:.1f} ms | P95: {pct[1]:.1f} ms | P99: {pct[2]:.1f} ms"
    )
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Offline metrics visualisation
# ---------------------------------------------------------------------------


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[list] = None,
    title: str = "Confusion Matrix",
) -> None:
    """Plot a confusion matrix with percentage labels.

    Parameters
    ----------
    cm : np.ndarray
        Square confusion matrix from ``sklearn.metrics.confusion_matrix``.
    class_names : list, optional
        Tick labels.
    title : str
        Plot title.
    """
    import matplotlib.pyplot as plt  # type: ignore

    fig, ax = plt.subplots(figsize=(6, 5))
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)
    if class_names:
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center", fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def plot_proportional_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Proportional Decoding",
) -> None:
    """Scatter and time-series plot for proportional decoding results.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth activation levels.
    y_pred : np.ndarray
        Predicted activation levels.
    title : str
        Figure title.
    """
    import matplotlib.pyplot as plt  # type: ignore
    from sklearn.metrics import r2_score  # type: ignore

    r2 = r2_score(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"{title}  (R² = {r2:.3f})")

    axes[0].scatter(y_true, y_pred, alpha=0.4, s=10)
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axes[0].plot([mn, mx], [mn, mx], "r--")
    axes[0].set_xlabel("True activation")
    axes[0].set_ylabel("Predicted activation")

    axes[1].plot(y_true, label="True", lw=0.8)
    axes[1].plot(y_pred, label="Predicted", lw=0.8, alpha=0.8)
    axes[1].set_xlabel("Window index")
    axes[1].set_ylabel("Activation")
    axes[1].legend()

    plt.tight_layout()
    plt.show()
