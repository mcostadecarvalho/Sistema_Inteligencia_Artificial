"""
Volitional control mapping: offline training and online inference.

Two mapper types are provided:
- ``GestureClassifier`` – discrete gesture recognition (LDA / SVM)
- ``ProportionalRegressor`` – continuous activation level (ridge regression)

Both share the ``fit`` / ``predict`` / ``save`` / ``load`` interface.
"""

from __future__ import annotations

import pathlib
from typing import Union

import joblib  # type: ignore
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis  # type: ignore
from sklearn.linear_model import RidgeCV  # type: ignore
from sklearn.preprocessing import StandardScaler  # type: ignore
from sklearn.pipeline import Pipeline  # type: ignore
from sklearn.svm import SVC  # type: ignore


# ---------------------------------------------------------------------------
# Gesture classifier (LDA / SVM)
# ---------------------------------------------------------------------------


class GestureClassifier:
    """Discrete gesture classifier built on a feature vector pipeline.

    Parameters
    ----------
    method : str
        ``"lda"`` (default) or ``"svm"``.
    svm_kernel : str
        SVM kernel type (only used when ``method="svm"``).  Default ``"rbf"``.
    """

    SUPPORTED = {"lda", "svm"}

    def __init__(self, method: str = "lda", svm_kernel: str = "rbf") -> None:
        if method not in self.SUPPORTED:
            raise ValueError(f"method must be one of {self.SUPPORTED}")
        if method == "lda":
            clf = LinearDiscriminantAnalysis(solver="svd")
        else:
            clf = SVC(kernel=svm_kernel, probability=True)

        self._pipeline = Pipeline(
            [("scaler", StandardScaler()), ("clf", clf)]
        )
        self._fitted = False
        self.classes_: np.ndarray = np.array([])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GestureClassifier":
        """Train on feature matrix *X* ``(n_windows, n_features)`` and labels *y*.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix, one row per window.
        y : np.ndarray
            Integer class labels.
        """
        self._pipeline.fit(X, y)
        self.classes_ = self._pipeline.named_steps["clf"].classes_
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels for rows in *X*."""
        self._check_fitted()
        return self._pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability matrix ``(n_samples, n_classes)``."""
        self._check_fitted()
        return self._pipeline.predict_proba(X)

    def save(self, path: Union[str, pathlib.Path]) -> None:
        """Persist the trained pipeline to *path* (joblib pickle)."""
        self._check_fitted()
        joblib.dump(self._pipeline, path)

    @classmethod
    def load(cls, path: Union[str, pathlib.Path]) -> "GestureClassifier":
        """Load a previously saved classifier."""
        obj = cls.__new__(cls)
        obj._pipeline = joblib.load(path)
        obj._fitted = True
        obj.classes_ = obj._pipeline.named_steps["clf"].classes_
        return obj

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")


# ---------------------------------------------------------------------------
# Proportional regressor (ridge regression)
# ---------------------------------------------------------------------------


class ProportionalRegressor:
    """Continuous activation level regressor for proportional EMG control.

    Uses ``RidgeCV`` so the regularisation strength is selected
    automatically by leave-one-out cross-validation during training.

    Parameters
    ----------
    alphas : array-like
        Ridge regularisation candidates for ``RidgeCV``.
    """

    def __init__(self, alphas=(0.1, 1.0, 10.0, 100.0)) -> None:
        self._pipeline = Pipeline(
            [("scaler", StandardScaler()), ("reg", RidgeCV(alphas=alphas))]
        )
        self._fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ProportionalRegressor":
        """Train on feature matrix *X* and continuous target *y*.

        Parameters
        ----------
        X : np.ndarray
            Shape ``(n_windows, n_features)``.
        y : np.ndarray
            Shape ``(n_windows,)`` – continuous activation level [0, 1].
        """
        self._pipeline.fit(X, y)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict activation level for rows in *X*."""
        self._check_fitted()
        preds = self._pipeline.predict(X)
        return np.clip(preds, 0.0, 1.0)

    def save(self, path: Union[str, pathlib.Path]) -> None:
        self._check_fitted()
        joblib.dump(self._pipeline, path)

    @classmethod
    def load(cls, path: Union[str, pathlib.Path]) -> "ProportionalRegressor":
        obj = cls.__new__(cls)
        obj._pipeline = joblib.load(path)
        obj._fitted = True
        return obj

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
