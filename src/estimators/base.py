"""
Base interface for all difficulty / computation estimators.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
import numpy as np


class BaseEstimator(ABC):
    """
    Abstract base class providing a uniform interface for all 5 estimators.
    Predicts required computational depth in {2, 4, 6, 8, 10}.
    """

    def __init__(self, name: str, allowed_depths: Optional[List[int]] = None):
        self.name = name
        self.allowed_depths = sorted(allowed_depths if allowed_depths is not None else [2, 4, 6, 8, 10])
        self.is_fitted = False

    @abstractmethod
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        val_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> "BaseEstimator":
        """
        Fit the estimator strictly using training data.
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict required depth in allowed_depths for given input representations/scalars.
        """
        pass

    def save(self, filepath: str) -> None:
        """Serialize fitted parameters."""
        pass

    def load(self, filepath: str) -> None:
        """Deserialize fitted parameters."""
        pass
