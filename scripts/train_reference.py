"""
Script to train the reference Vision Transformer on CIFAR-10.
"""

import sys
import os
import argparse

# Ensure dynamic_vit_project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.utils import load_config
from src.train import train_reference_vit


def parse_args():
    parser = argparse.ArgumentParser(description="Train Reference ViT on CIFAR-10")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Override learning rate",
    )
    parser.add_argument(
        "--subset-train-size",
        type=int,
        default=None,
        help="Limit number of training samples (useful for CPU/fast testing)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--save-name",
        type=str,
        default="reference_vit.pt",
        help="Name of saved checkpoint file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    # Overrides
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr

    print("=" * 60)
    print("Stage 1: Training Reference Vision Transformer")
    print(f"Epochs: {config['training']['epochs']}")
    print(f"Batch size: {config['training']['batch_size']}")
    print(f"Learning rate: {config['training']['learning_rate']}")
    print("=" * 60)

    train_reference_vit(
        config=config,
        max_train_samples=args.subset_train_size,
        save_dir=args.save_dir,
        save_name=args.save_name,
    )


if __name__ == "__main__":
    main()
