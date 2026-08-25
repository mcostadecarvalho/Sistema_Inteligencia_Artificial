"""
HDF5 session recorder and data-loading helpers.
"""

from __future__ import annotations

import pathlib
import time
from typing import Optional, Union

import numpy as np


class SessionRecorder:
    """Incrementally append EMG windows and labels to an HDF5 file.

    Parameters
    ----------
    path : path-like
        Output HDF5 file path.
    n_channels : int
        Number of EMG channels per window.
    window_samples : int
        Samples per window.
    """

    def __init__(
        self,
        path: Union[str, pathlib.Path],
        n_channels: int,
        window_samples: int,
    ) -> None:
        try:
            import h5py  # type: ignore
        except ImportError as exc:
            raise ImportError("h5py is required. Install with: pip install h5py") from exc

        import h5py  # type: ignore

        self._path = pathlib.Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._f = h5py.File(self._path, "w")
        self._emg_ds = self._f.create_dataset(
            "emg",
            shape=(0, window_samples, n_channels),
            maxshape=(None, window_samples, n_channels),
            dtype="float32",
            compression="gzip",
        )
        self._label_ds = self._f.create_dataset(
            "labels",
            shape=(0,),
            maxshape=(None,),
            dtype="int32",
        )
        self._activation_ds = self._f.create_dataset(
            "activation",
            shape=(0,),
            maxshape=(None,),
            dtype="float32",
        )
        self._ts_ds = self._f.create_dataset(
            "timestamps",
            shape=(0,),
            maxshape=(None,),
            dtype="float64",
        )
        self._f.attrs["created"] = time.time()

    def append(
        self,
        emg_window: np.ndarray,
        label: int = 0,
        activation: float = 0.0,
    ) -> None:
        """Append one window to the file.

        Parameters
        ----------
        emg_window : np.ndarray
            Shape ``(window_samples, n_channels)``.
        label : int
            Discrete gesture label.
        activation : float
            Continuous activation level.
        """
        n = self._emg_ds.shape[0] + 1
        self._emg_ds.resize(n, axis=0)
        self._emg_ds[-1] = emg_window.astype("float32")
        self._label_ds.resize(n, axis=0)
        self._label_ds[-1] = int(label)
        self._activation_ds.resize(n, axis=0)
        self._activation_ds[-1] = float(activation)
        self._ts_ds.resize(n, axis=0)
        self._ts_ds[-1] = time.time()

    def close(self) -> None:
        self._f.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_session(path: Union[str, pathlib.Path]) -> dict:
    """Load a recorded session from an HDF5 file.

    Returns
    -------
    dict
        Keys: ``emg``, ``labels``, ``activation``, ``timestamps``.
    """
    import h5py  # type: ignore

    with h5py.File(path, "r") as f:
        return {
            "emg": f["emg"][:],
            "labels": f["labels"][:],
            "activation": f["activation"][:],
            "timestamps": f["timestamps"][:],
        }
