"""
Metric calculations for model predictions across computational depths.
"""

from typing import Dict, Any, Tuple
import torch
import torch.nn.functional as F


def compute_probability_metrics(logits: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Compute top-1 confidence, top-2 confidence, prediction margin, and entropy
    from raw model logits.

    Args:
        logits: Tensor of shape (B, num_classes).

    Returns:
        Dictionary containing tensors of shape (B,):
          - 'top1_confidence'
          - 'top2_confidence'
          - 'prediction_margin'
          - 'entropy'
          - 'predicted_class'
    """
    probs = F.softmax(logits, dim=-1)  # (B, num_classes)
    log_probs = F.log_softmax(logits, dim=-1)  # (B, num_classes)

    # Top-2 values and indices
    top2_probs, top2_indices = torch.topk(probs, k=2, dim=-1)
    top1_confidence = top2_probs[:, 0]
    top2_confidence = top2_probs[:, 1]
    predicted_class = top2_indices[:, 0]

    # Margin: top1 - top2
    prediction_margin = top1_confidence - top2_confidence

    # Numerically stable entropy: H(p) = -sum(p * log(p))
    # Using log_probs prevents underflow/NaN from log(0)
    entropy = -torch.sum(probs * log_probs, dim=-1)
    # Clamp to zero to eliminate negative floating-point epsilon
    entropy = torch.clamp(entropy, min=0.0)

    return {
        "predicted_class": predicted_class,
        "top1_confidence": top1_confidence,
        "top2_confidence": top2_confidence,
        "prediction_margin": prediction_margin,
        "entropy": entropy,
    }


def evaluate_batch_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    final_predictions: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Compute all required profile metrics for a batch at a specific depth.

    Args:
        logits: Logits at current depth (B, num_classes).
        targets: Ground truth class targets (B,).
        final_predictions: Predictions from depth-10 model (B,).

    Returns:
        Dictionary of computed metric tensors.
    """
    prob_metrics = compute_probability_metrics(logits)
    predicted_class = prob_metrics["predicted_class"]

    correct = (predicted_class == targets).long()
    agrees_with_final = (predicted_class == final_predictions).long()

    prob_metrics["correct"] = correct
    prob_metrics["agrees_with_final"] = agrees_with_final
    return prob_metrics
