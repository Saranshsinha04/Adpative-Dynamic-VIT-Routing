"""
Automated validation checks verifying all experimental criteria from Section 27.
"""

import os
import sys
import pytest
import pandas as pd
import numpy as np

# Ensure dynamic_vit_project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def test_computational_profiles_validation():
    """Verify all section 27 constraints on generated dataset."""
    csv_path = "data/profiles/computational_profiles.csv"
    assert os.path.exists(csv_path), f"File {csv_path} not found. Run generate_profiles.py first."

    df = pd.read_csv(csv_path)

    # 1. Dataset checks
    unique_images = df["image_id"].nunique()
    assert unique_images == 100, f"Expected 100 unique images, found {unique_images}"

    unique_classes = df["true_class"].nunique()
    assert unique_classes == 10, f"Expected 10 classes, found {unique_classes}"

    # Verify 10 images per class
    images_per_class = df.groupby("true_class")["image_id"].nunique()
    for cls_idx, count in images_per_class.items():
        assert count == 10, f"Class {cls_idx} has {count} images, expected 10"

    # 2. Depth checks
    depth_counts = df.groupby("image_id")["depth"].nunique()
    assert (depth_counts == 5).all(), "Every image must have exactly 5 depth records"

    total_rows = len(df)
    assert total_rows == 500, f"Expected exactly 500 rows, found {total_rows}"

    expected_depths = [2, 4, 6, 8, 10]
    assert sorted(df["depth"].unique().tolist()) == expected_depths, f"Expected depths {expected_depths}"

    # 3. Prediction checks
    assert df["predicted_class"].min() >= 0, "Predicted class must be >= 0"
    assert df["predicted_class"].max() <= 9, "Predicted class must be <= 9"

    # 4. Probability checks
    assert (df["top1_confidence"] >= 0.0).all(), "top1_confidence must be >= 0"
    assert (df["top1_confidence"] <= 1.0 + 1e-5).all(), "top1_confidence must be <= 1"

    assert (df["top2_confidence"] >= 0.0).all(), "top2_confidence must be >= 0"
    assert (df["top2_confidence"] <= 1.0 + 1e-5).all(), "top2_confidence must be <= 1"

    assert (df["entropy"] >= -1e-6).all(), "entropy must be non-negative"

    assert (df["prediction_margin"] >= -1e-6).all(), "margin must be >= 0"
    assert (df["prediction_margin"] <= 1.0 + 1e-5).all(), "margin must be <= 1"

    assert (df["top1_confidence"] >= df["top2_confidence"] - 1e-6).all(), "top1 must be >= top2"

    # 5. Logical checks
    expected_correct = (df["predicted_class"] == df["true_class"]).astype(int)
    assert (df["correct"] == expected_correct).all(), "Logical error: correct != (predicted == true)"

    # Final agreement check (depth 10 prediction for each image)
    depth10_preds = df[df["depth"] == 10].set_index("image_id")["predicted_class"]
    df_with_final = df.copy()
    df_with_final["final_pred"] = df_with_final["image_id"].map(depth10_preds)
    expected_agree = (df_with_final["predicted_class"] == df_with_final["final_pred"]).astype(int)
    assert (df["agrees_with_final"] == expected_agree).all(), "Logical error in agrees_with_final"

    # 6. Depth ordering / FLOP monotonicity
    flops_by_depth = df.groupby("depth")["estimated_flops"].first().to_dict()
    for i in range(len(expected_depths) - 1):
        d1, d2 = expected_depths[i], expected_depths[i + 1]
        assert flops_by_depth[d1] < flops_by_depth[d2], f"FLOPs must increase with depth: {d1} vs {d2}"

    print("All Section 27 validation checks passed successfully!")


if __name__ == "__main__":
    test_computational_profiles_validation()
