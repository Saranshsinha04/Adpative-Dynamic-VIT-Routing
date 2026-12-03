"""
Confidence-based computational depth estimator.
Uses early (depth 2) top-1 confidence to predict required depth.
Thresholds are fitted strictly on the training split to minimize ordinal depth error.
"""

import os
import json
from typing import Optional, Tuple, List
import numpy as np
from scipy.optimize import minimize

try:
    from src.estimators.base import BaseEstimator
except ImportError:
    from .base import BaseEstimator


class ConfidenceEstimator(BaseEstimator):
    """
    Estimator 1: Maps early top-1 confidence -> required depth in {2, 4, 6, 8, 10}.
    Higher confidence indicates earlier convergence (lower required depth).
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None):
        super().__init__(name="Confidence", allowed_depths=allowed_depths)
        self.thresholds: List[float] = []  # [th_2, th_4, th_6, th_8] in descending order

    def _predict_with_thresholds(self, X: np.ndarray, th: np.ndarray) -> np.ndarray:
        # th has len(allowed_depths)-1 values in descending order
        cutoff_depths = self.allowed_depths[:-1]
        max_depth = self.allowed_depths[-1]
        preds = np.full(len(X), fill_value=max_depth, dtype=int)
        for idx in range(len(cutoff_depths) - 1, -1, -1):
            preds[X >= th[idx]] = cutoff_depths[idx]
        return preds

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "ConfidenceEstimator":
        """
        Fit len(allowed_depths)-1 decision boundaries strictly using X_train to minimize ordinal error.
        """
        X = np.asarray(X_train).reshape(-1)
        y = np.asarray(y_train).reshape(-1)

        cutoff_depths = self.allowed_depths[:-1]
        n_th = len(cutoff_depths)
        props = [np.mean(y <= d) for d in cutoff_depths]

        # Higher confidence -> lower depth
        q_init = [
            np.quantile(X, max(0.01, min(0.99, 1.0 - p)))
            for p in props
        ]
        # Sort descending
        th_init = sorted(q_init, reverse=True)

        # Grid / coordinate search refinement to minimize training MADE
        best_th = np.array(th_init, dtype=float)
        best_loss = np.mean(np.abs(self._predict_with_thresholds(X, best_th) - y))

        # Coordinate descent over candidate percentiles
        candidates = np.percentile(X, np.linspace(5, 95, 30))
        for _ in range(3):
            for i in range(n_th):
                for c in candidates:
                    curr_th = best_th.copy()
                    curr_th[i] = c
                    # Maintain descending order: th[0] >= th[1] >= ... >= th[n_th-1]
                    if i > 0 and curr_th[i] > curr_th[i - 1]:
                        continue
                    if i < n_th - 1 and curr_th[i] < curr_th[i + 1]:
                        continue
                    loss = np.mean(np.abs(self._predict_with_thresholds(X, curr_th) - y))
                    if loss < best_loss:
                        best_loss = loss
                        best_th = curr_th

        self.thresholds = [float(t) for t in best_th]
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict"
        X = np.asarray(X).reshape(-1)
        return self._predict_with_thresholds(X, np.array(self.thresholds))

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump({"name": self.name, "thresholds": self.thresholds}, f, indent=4)

    def load(self, filepath: str) -> None:
        with open(filepath, "r") as f:
            data = json.load(f)
        self.thresholds = [float(t) for t in data["thresholds"]]
        self.is_fitted = True
