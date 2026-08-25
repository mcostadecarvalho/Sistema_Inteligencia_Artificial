"""
Offline training script for the volitional control mapper.

Usage
-----
    python -m BCI_EMG.control.train_offline \
        --data session.h5 \
        --task gesture \
        --method lda \
        --model_out models/gesture_lda.pkl

The HDF5 file is expected to have:
    - /emg          float32 array (n_samples, n_channels)
    - /labels       int32 array   (n_windows,)   for gesture tasks
    - /activation   float32 array (n_windows,)   for proportional tasks

Both /emg and /labels|/activation must already be window-synchronised, i.e.
each row in /labels corresponds to the feature window starting at
window_index * hop_samples.
"""

from __future__ import annotations

import argparse
import pathlib

import h5py  # type: ignore
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score  # type: ignore

from ..processing.features import extract_features
from .mapper import GestureClassifier, ProportionalRegressor


def load_windows(
    emg: np.ndarray,
    window_samples: int,
    hop_samples: int,
) -> np.ndarray:
    """Slide a window over *emg* and stack feature vectors.

    Returns
    -------
    np.ndarray
        Shape ``(n_windows, n_features)``.
    """
    n_samples = emg.shape[0]
    features = []
    start = 0
    while start + window_samples <= n_samples:
        w = emg[start : start + window_samples]
        features.append(extract_features(w))
        start += hop_samples
    return np.array(features)


def train_gesture(
    data_path: pathlib.Path,
    model_out: pathlib.Path,
    method: str,
    window_ms: int,
    overlap_pct: float,
    sample_rate: int,
) -> None:
    window_samples = int(window_ms * sample_rate / 1000)
    hop_samples = int(window_samples * (1 - overlap_pct))

    with h5py.File(data_path, "r") as f:
        emg = f["emg"][:]
        labels = f["labels"][:]

    X = load_windows(emg, window_samples, hop_samples)
    y = labels[: len(X)]

    clf = GestureClassifier(method=method)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf._pipeline, X, y, cv=cv, scoring="accuracy")
    print(f"Cross-val accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    clf.fit(X, y)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    clf.save(model_out)
    print(f"Model saved to {model_out}")


def train_proportional(
    data_path: pathlib.Path,
    model_out: pathlib.Path,
    window_ms: int,
    overlap_pct: float,
    sample_rate: int,
) -> None:
    window_samples = int(window_ms * sample_rate / 1000)
    hop_samples = int(window_samples * (1 - overlap_pct))

    with h5py.File(data_path, "r") as f:
        emg = f["emg"][:]
        activation = f["activation"][:]

    X = load_windows(emg, window_samples, hop_samples)
    y = activation[: len(X)]

    reg = ProportionalRegressor()
    from sklearn.model_selection import cross_val_score  # type: ignore
    scores = cross_val_score(reg._pipeline, X, y, cv=5, scoring="r2")
    print(f"Cross-val R²: {scores.mean():.3f} ± {scores.std():.3f}")

    reg.fit(X, y)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    reg.save(model_out)
    print(f"Model saved to {model_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline EMG mapper training")
    parser.add_argument("--data", required=True, type=pathlib.Path)
    parser.add_argument("--task", choices=["gesture", "proportional"], default="gesture")
    parser.add_argument("--method", choices=["lda", "svm"], default="lda")
    parser.add_argument("--model_out", required=True, type=pathlib.Path)
    parser.add_argument("--window_ms", type=int, default=200)
    parser.add_argument("--overlap_pct", type=float, default=0.5)
    parser.add_argument("--sample_rate", type=int, default=1000)
    args = parser.parse_args()

    if args.task == "gesture":
        train_gesture(args.data, args.model_out, args.method, args.window_ms, args.overlap_pct, args.sample_rate)
    else:
        train_proportional(args.data, args.model_out, args.window_ms, args.overlap_pct, args.sample_rate)


if __name__ == "__main__":
    main()
