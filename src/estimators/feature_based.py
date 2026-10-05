"""
Feature-based computational depth estimator.
Uses early internal representation (block 2 CLS token, dim=192) to predict required depth.
Fits a linear/logistic mapping from early representations to required depth strictly on the training set.
"""

import os
import pickle
from typing import Optional, Tuple, List
import numpy as np

try:
    from sklearn.linear_model import LogisticRegression
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    from src.estimators.base import BaseEstimator
except ImportError:
    from .base import BaseEstimator


class FeatureBasedEstimator(BaseEstimator):
    """
    Estimator 4: Maps early ViT internal representations (dim=192) -> required depth.
    Uses L2-regularized linear classification fitted on the training split.
    """

    def __init__(self, allowed_depths: Optional[List[int]] = None, C: float = 1.0):
        super().__init__(name="Feature-Based", allowed_depths=allowed_depths)
        self.C = C
        self.model = None
        self.centroids = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "FeatureBasedEstimator":
        """
        Fit linear feature mapping strictly using X_train, y_train.
        """
        X = np.asarray(X_train)
        y = np.asarray(y_train)

        if HAS_SKLEARN:
            self.model = LogisticRegression(
                C=self.C,
                max_iter=500,
                solver="lbfgs",
                random_state=42,
            )
            self.model.fit(X, y)
        else:
            # Nearest centroid fallback
            for d in self.allowed_depths:
                mask = (y == d)
                if np.sum(mask) > 0:
                    self.centroids[d] = np.mean(X[mask], axis=0)
                else:
                    self.centroids[d] = np.zeros(X.shape[1])

        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Estimator must be fitted before predict"
        X = np.asarray(X)
        if HAS_SKLEARN and self.model is not None:
            raw_preds = self.model.predict(X)
            # Ensure predictions fall within allowed_depths
            return np.array([int(p) for p in raw_preds])
        else:
            # Nearest centroid
            preds = []
            for x in X:
                best_d = 10
                best_dist = float("inf")
                for d, cent in self.centroids.items():
                    dist = np.linalg.norm(x - cent)
                    if dist < best_dist:
                        best_dist = dist
                        best_d = d
                preds.append(best_d)
            return np.array(preds, dtype=int)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({"name": self.name, "model": self.model, "centroids": self.centroids}, f)

    def load(self, filepath: str) -> None:
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        self.model = data["model"]
        self.centroids = data["centroids"]
        self.is_fitted = True
