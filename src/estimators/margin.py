"""
Prediction margin-based computational depth estimator.
Uses early (depth 2) margin (top1 - top2) to predict required depth.
Larger margin indicates earlier convergence (lower required depth).
Thresholds are fitted strictly on the training split to minimize ordinal depth error.
"""

import os
import json
from typing import Optional, Tuple, List
import numpy as np

try:
    from src.estimators.base import BaseEstimator
except ImportError:
    from .base import BaseEstimator


class MarginEstimator(BaseEstimator):
    """
    Estimator 3: Maps early prediction margin -> required depth in {2, 4, 6, 8, 10}.
    Larger margin indicates earlier convergence.
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None):
        super().__init__(name="Prediction Margin", allowed_depths=allowed_depths)
        self.thresholds: List[float] = []  # [th_2, th_4, th_6, th_8] in descending order

    def _predict_with_thresholds(self, X: np.ndarray, th: np.ndarray) -> np.ndarray:
        # th has 4 values in descending order: th[0] > th[1] > th[2] > th[3]
        # x >= th[0] -> 2
        # x >= th[1] -> 4
        # x >= th[2] -> 6
        # x >= th[3] -> 8
        # else -> 10
        preds = np.full(len(X), fill_value=10, dtype=int)
        preds[X >= th[3]] = 8
        preds[X >= th[2]] = 6
        preds[X >= th[1]] = 4
        preds[X >= th[0]] = 2
        return preds

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "MarginEstimator":
        """
        Fit 4 decision boundaries strictly using X_train to minimize ordinal error.
        """
        X = np.asarray(X_train).reshape(-1)
        y = np.asarray(y_train).reshape(-1)

        p2 = np.mean(y <= 2)
        p4 = np.mean(y <= 4)
        p6 = np.mean(y <= 6)
        p8 = np.mean(y <= 8)

        # Larger margin -> lower depth
        q_init = [
            np.quantile(X, max(0.01, min(0.99, 1.0 - p2))),
            np.quantile(X, max(0.01, min(0.99, 1.0 - p4))),
            np.quantile(X, max(0.01, min(0.99, 1.0 - p6))),
            np.quantile(X, max(0.01, min(0.99, 1.0 - p8))),
        ]
        th_init = sorted(q_init, reverse=True)

        best_th = np.array(th_init)
        best_loss = np.mean(np.abs(self._predict_with_thresholds(X, best_th) - y))

        candidates = np.percentile(X, np.linspace(5, 95, 30))
        for _ in range(3):
            for i in range(4):
                for c in candidates:
                    curr_th = best_th.copy()
                    curr_th[i] = c
                    # Maintain descending order
                    if i > 0 and curr_th[i] > curr_th[i - 1]:
                        continue
                    if i < 3 and curr_th[i] < curr_th[i + 1]:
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
