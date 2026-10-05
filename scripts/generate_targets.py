"""
Script to derive reference depth targets from computational profiles.
"""

import os
import sys
import argparse
import pandas as pd

# Add dynamic_vit_project to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.targets.reference_depth import compute_reference_targets


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Reference Depth Targets")
    parser.add_argument(
        "--profiles-path",
        type=str,
        default="data/profiles/computational_profiles.csv",
        help="Path to computational profiles CSV or Parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/targets",
        help="Directory to save reference_targets.csv",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not os.path.exists(args.profiles_path):
        # Fallback to dynamic_vit_results if profiles not found in data/profiles
        fallback = "dynamic_vit_results/data/profiles/computational_profiles.csv"
        if os.path.exists(fallback):
            print(f"[Targets] Primary profiles not found. Using fallback: {fallback}")
            args.profiles_path = fallback
        else:
            raise FileNotFoundError(f"Profiles dataset not found at {args.profiles_path}")

    print(f"[Targets] Loading profiles from: {args.profiles_path}")
    if args.profiles_path.endswith(".parquet"):
        df_profiles = pd.read_parquet(args.profiles_path)
    else:
        df_profiles = pd.read_csv(args.profiles_path)

    df_targets = compute_reference_targets(df_profiles)

    os.makedirs(args.output_dir, exist_ok=True)
    out_csv = os.path.join(args.output_dir, "reference_targets.csv")
    df_targets.to_csv(out_csv, index=False)

    print(f"[Targets] Reference targets generated successfully ({len(df_targets)} images).")
    print(f"[Targets] Saved to: {out_csv}")

    # Summary Statistics
    total_imgs = len(df_targets)
    valid_targets = df_targets["reference_required_depth"].dropna()
    full_failures = (df_targets["full_model_correct"] == 0).sum()

    print("\n--- TARGET SUMMARY ---")
    print(f"Total Images: {total_imgs}")
    print(f"Images with Valid Reference Target: {len(valid_targets)} ({len(valid_targets)/total_imgs*100:.1f}%)")
    print(f"Full-Model Failures (full_model_correct == 0): {full_failures} ({full_failures/total_imgs*100:.1f}%)")
    print("\nDistribution of reference_required_depth (for full_model_correct == 1):")
    dist = valid_targets.value_counts().sort_index()
    for d, count in dist.items():
        print(f"  Depth {int(d)}: {count} images ({count/len(valid_targets)*100:.1f}%)")

    print("\nDistribution of reference_stable_depth (all images):")
    dist_stable = df_targets["reference_stable_depth"].value_counts().sort_index()
    for d, count in dist_stable.items():
        print(f"  Depth {int(d)}: {count} images ({count/total_imgs*100:.1f}%)")


if __name__ == "__main__":
    main()
