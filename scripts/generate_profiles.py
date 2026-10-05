"""
Script to generate the reference computational-profile dataset.
Evaluates the reference ViT on a deterministic 100-image CIFAR-10 subset across depths [2, 4, 6, 8, 10].
"""

import sys
import os
import argparse
import platform
import torch

# Ensure dynamic_vit_project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config, set_seed, get_device
from src.model import ReferenceViT
from src.dataset import get_evaluation_dataloader
from src.profile_generator import ProfileGenerator


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Computational Profiles for CIFAR-10 Reference ViT")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/reference_vit.pt",
        help="Path to trained reference ViT checkpoint",
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=100,
        help="Total number of images to evaluate (must be images_per_class * 10)",
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=10,
        help="Number of images per CIFAR-10 class",
    )
    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=[2, 4, 6, 8, 10],
        help="Transformer block depths to evaluate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for depth evaluation",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test"],
        help="Dataset split to evaluate on ('train' or 'test')",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic subset selection",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Root data directory",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/profiles",
        help="Directory to save profile datasets (CSV and Parquet)",
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="results",
        help="Directory to save summaries, plots, and raw logits",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(args.seed)
    device = get_device()

    print("=" * 60)
    print("Stage 2: Generating Reference Computational Profiles")
    print(f"Device: {device}")
    print(f"Subset Size: {args.images_per_class * 10} images ({args.images_per_class} per class)")
    print(f"Depths: {args.depths}")
    print(f"Split: {args.split}")
    print("=" * 60)

    # 1. Initialize Reference Model
    model_cfg = config["model"]
    model = ReferenceViT(
        image_size=model_cfg.get("image_size", 32),
        patch_size=model_cfg.get("patch_size", 4),
        in_channels=model_cfg.get("in_channels", 3),
        embed_dim=model_cfg.get("embed_dim", 192),
        num_blocks=model_cfg.get("num_blocks", 10),
        num_heads=model_cfg.get("num_heads", 3),
        mlp_dim=model_cfg.get("mlp_dim", 768),
        dropout=0.0,  # Zero dropout for deterministic profiling
        attention_dropout=0.0,
        num_classes=model_cfg.get("num_classes", 10),
    )

    # 2. Load Checkpoint
    if os.path.exists(args.checkpoint):
        print(f"[Profiles] Loading checkpoint from: {args.checkpoint}")
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
    else:
        print(f"[Profiles] WARNING: Checkpoint {args.checkpoint} not found! Initializing with seed {args.seed} weights.")
        print("[Profiles] In strict experimental protocol, train_reference.py must be run first.")

    # 3. Create Deterministic Evaluation DataLoader
    train_split_bool = (args.split == "train")
    dataloader, selected_indices, selected_labels = get_evaluation_dataloader(
        root=os.path.join(args.data_dir, "raw"),
        train_split=train_split_bool,
        images_per_class=args.images_per_class,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    # 4. Prepare Metadata
    metadata = {
        "seed": args.seed,
        "dataset": "CIFAR-10",
        "split": args.split,
        "subset_size": len(selected_indices),
        "images_per_class": args.images_per_class,
        "depths": args.depths,
        "image_size": model_cfg.get("image_size", 32),
        "patch_size": model_cfg.get("patch_size", 4),
        "embed_dim": model_cfg.get("embed_dim", 192),
        "num_blocks": model_cfg.get("num_blocks", 10),
        "num_heads": model_cfg.get("num_heads", 3),
        "num_classes": model_cfg.get("num_classes", 10),
        "pytorch_version": torch.__version__,
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "device": str(device),
        "platform": platform.platform(),
        "checkpoint_used": args.checkpoint,
        "subset_cifar_indices": selected_indices,
    }

    # 5. Generate Profiles
    generator = ProfileGenerator(model=model, depths=args.depths, device=device)
    df_profiles = generator.generate_profiles(
        dataloader=dataloader,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        metadata=metadata,
    )

    print("\n[Profiles] Computational profile dataset generation completed successfully!")


if __name__ == "__main__":
    main()
