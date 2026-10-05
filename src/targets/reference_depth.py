"""
Reference target derivation for CIFAR-10 computational profiles.
Calculates reference_required_depth and reference_stable_depth following strict research rules.
"""

import os
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd


def compute_reference_targets(df_profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Derive the reference required depth and reference stable depth targets
    from the raw computational profiles dataset.

    Rules:
    1. full_model_pred: Prediction at depth 10.
    2. full_model_correct: 1 if full_model_pred == true_class, else 0.
    3. reference_stable_depth: Earliest evaluated depth d in [2, 4, 6, 8, 10]
       such that prediction matches full_model_pred at d and every subsequent depth.
    4. reference_required_depth:
       - If full_model_correct == 0: None / NaN (strict correctness target has no solution).
       - If full_model_correct == 1: Earliest evaluated depth d in [2, 4, 6, 8, 10]
         such that prediction is correct (matches true_class) and remains identical to
         full_model_pred at d and every subsequent depth.

    Args:
        df_profiles: Long-format DataFrame containing profile observations.

    Returns:
        DataFrame with 1 row per unique image containing derived reference targets
        and early (depth 2) behavioral signals.
    """
    rows: List[Dict[str, Any]] = []

    for img_id, grp in df_profiles.groupby("image_id"):
        grp_sorted = grp.sort_values(by="depth").reset_index(drop=True)
        depths = grp_sorted["depth"].tolist()
        preds = grp_sorted["predicted_class"].tolist()
        corrs = grp_sorted["correct"].tolist()
        
        true_cls = int(grp_sorted["true_class"].iloc[0])
        true_name = str(grp_sorted["true_class_name"].iloc[0])
        ds_idx = int(grp_sorted["dataset_index"].iloc[0])

        # Full depth (10 blocks) reference
        idx_10 = depths.index(10)
        full_pred = int(preds[idx_10])
        full_pred_name = str(grp_sorted["predicted_class_name"].iloc[idx_10])
        full_correct = int(full_pred == true_cls)

        # 1. Calculate reference_stable_depth:
        # Earliest depth d such that for all d' >= d, preds[d'] == full_pred
        stable_depth = None
        for i, d in enumerate(depths):
            # Check if all subsequent predictions match full_pred
            if all(preds[j] == full_pred for j in range(i, len(depths))):
                stable_depth = d
                break

        # 2. Calculate reference_required_depth:
        # If full model is incorrect, there is no depth that stabilizes on the correct answer
        required_depth = None
        if full_correct == 1:
            for i, d in enumerate(depths):
                # Must be correct and match full_pred at d and all subsequent depths
                if all(corrs[j] == 1 and preds[j] == full_pred for j in range(i, len(depths))):
                    required_depth = d
                    break

        # 3. Extract Early Signals (at EARLY_DEPTH = 2)
        idx_2 = depths.index(2)
        row_d2 = grp_sorted.iloc[idx_2]
        
        early_conf = float(row_d2["top1_confidence"])
        early_ent = float(row_d2["entropy"])
        early_margin = float(row_d2["prediction_margin"])
        early_pred = int(row_d2["predicted_class"])
        early_pred_name = str(row_d2["predicted_class_name"])
        early_correct = int(row_d2["correct"])

        rows.append({
            "image_id": img_id,
            "dataset_index": ds_idx,
            "true_class": true_cls,
            "true_class_name": true_name,
            "full_model_pred": full_pred,
            "full_model_pred_name": full_pred_name,
            "full_model_correct": full_correct,
            "reference_required_depth": required_depth,
            "reference_stable_depth": stable_depth,
            "early_depth": 2,
            "early_confidence": early_conf,
            "early_entropy": early_ent,
            "early_margin": early_margin,
            "early_prediction": early_pred,
            "early_prediction_name": early_pred_name,
            "early_correct": early_correct,
        })

    df_targets = pd.DataFrame(rows)
    df_targets.sort_values(by="image_id", inplace=True)
    df_targets.reset_index(drop=True, inplace=True)
    return df_targets
