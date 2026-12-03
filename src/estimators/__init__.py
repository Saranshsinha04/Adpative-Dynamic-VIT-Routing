"""
Five computational depth estimators for Difficulty-Aware Dynamic Computation.
"""

from .base import BaseEstimator
from .confidence import ConfidenceEstimator
from .entropy import EntropyEstimator
from .margin import MarginEstimator
from .feature_based import FeatureBasedEstimator
from .learned import LearnedMLPEstimator
from .combined import (
    build_hybrid_depth2_features,
    MultiScalarFusionEstimator,
    HybridFeatureScalarMLP,
    StackedMetaEnsembleEstimator,
    SafetyConservativeEnsembleEstimator,
)
from .skdr import (
    SurvivalDepthEstimator,
    DepthReliabilityCalibrator,
    SpeculativeDepthRouter,
)

__all__ = [
    "BaseEstimator",
    "ConfidenceEstimator",
    "EntropyEstimator",
    "MarginEstimator",
    "FeatureBasedEstimator",
    "LearnedMLPEstimator",
    "build_hybrid_depth2_features",
    "MultiScalarFusionEstimator",
    "HybridFeatureScalarMLP",
    "StackedMetaEnsembleEstimator",
    "SafetyConservativeEnsembleEstimator",
    "SurvivalDepthEstimator",
    "DepthReliabilityCalibrator",
    "SpeculativeDepthRouter",
]
