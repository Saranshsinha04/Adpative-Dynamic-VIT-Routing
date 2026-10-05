"""
Utility functions for random seeding, device detection, config handling, and FLOP calculation.
"""

import os
import random
import json
import yaml
from typing import Dict, Any, Tuple
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set seeds across Python, NumPy, and PyTorch for rigorous reproducibility.

    Args:
        seed: Integer seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """
    Automatically detect and return the best available hardware device.
    Prioritizes CUDA, then MPS (Apple Silicon), then CPU.

    Returns:
        torch.device instance.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    return device


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to YAML configuration.

    Returns:
        Dictionary of configuration options.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def save_json(data: Dict[str, Any], filepath: str) -> None:
    """
    Save dictionary as a nicely formatted JSON file.

    Args:
        data: Dictionary to save.
        filepath: Target output file path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)


def compute_analytical_flops(
    image_size: int = 32,
    patch_size: int = 4,
    in_channels: int = 3,
    embed_dim: int = 192,
    num_heads: int = 3,
    mlp_dim: int = 768,
    num_classes: int = 10,
    depth: int = 10
) -> Tuple[int, int]:
    """
    Deterministically computes analytical floating point operations (FLOPs)
    for a Vision Transformer executed up to a specified depth.

    Convention:
    - 1 Multiply-Accumulate (MAC) is counted as 2 FLOPs (1 multiply + 1 addition).
    - Includes patch projection, self-attention (QKV, QK^T, softmax, AV, projection),
      MLP (linear1, GELU, linear2), residual additions, LayerNorms, and final classifier head.

    Args:
        image_size: Height/width of square input image.
        patch_size: Height/width of square patch.
        in_channels: Number of input channels (RGB=3).
        embed_dim: Token embedding dimension (192).
        num_heads: Number of attention heads (3).
        mlp_dim: Hidden dimension of feed-forward network (768).
        num_classes: Number of classification classes (10).
        depth: Number of Transformer blocks executed.

    Returns:
        Tuple of (flops_at_depth, cumulative_flops).
    """
    num_patches = (image_size // patch_size) ** 2  # 8 * 8 = 64
    seq_len = num_patches + 1  # 64 + 1 CLS token = 65
    head_dim = embed_dim // num_heads  # 64

    # 1. Patch Embedding (Conv2d: kernel 4x4, stride 4, in=3, out=192)
    # Per patch: 2 * (3 * 4 * 4) * 192 FLOPs across 64 patches
    flops_patch_embed = 2 * (in_channels * patch_size * patch_size) * embed_dim * num_patches

    # 2. Per Transformer Block FLOPs
    # LN1: 2 FLOPs per element (mean, variance, scale, shift) -> 2 * seq_len * embed_dim
    flops_ln1 = 2 * seq_len * embed_dim

    # Multi-Head Attention:
    # QKV projection: 2 * seq_len * embed_dim * (3 * embed_dim)
    flops_qkv = 2 * seq_len * embed_dim * (3 * embed_dim)

    # Q * K^T: h * (2 * seq_len * head_dim * seq_len)
    flops_qk = 2 * num_heads * seq_len * head_dim * seq_len

    # Softmax on (seq_len, seq_len): approx 3 FLOPs per cell (max-sub, exp, sum-div)
    flops_softmax = 3 * num_heads * seq_len * seq_len

    # Attn * V: h * (2 * seq_len * seq_len * head_dim)
    flops_av = 2 * num_heads * seq_len * seq_len * head_dim

    # Output projection: 2 * seq_len * embed_dim * embed_dim
    flops_out_proj = 2 * seq_len * embed_dim * embed_dim

    # Residual addition 1: seq_len * embed_dim
    flops_res1 = seq_len * embed_dim

    # LN2: 2 * seq_len * embed_dim
    flops_ln2 = 2 * seq_len * embed_dim

    # MLP:
    # Linear 1: 2 * seq_len * embed_dim * mlp_dim
    flops_mlp1 = 2 * seq_len * embed_dim * mlp_dim
    # GELU activation: approx 1 FLOP per activation
    flops_act = seq_len * mlp_dim
    # Linear 2: 2 * seq_len * mlp_dim * embed_dim
    flops_mlp2 = 2 * seq_len * mlp_dim * embed_dim
    # Residual addition 2: seq_len * embed_dim
    flops_res2 = seq_len * embed_dim

    flops_per_block = (
        flops_ln1
        + flops_qkv
        + flops_qk
        + flops_softmax
        + flops_av
        + flops_out_proj
        + flops_res1
        + flops_ln2
        + flops_mlp1
        + flops_act
        + flops_mlp2
        + flops_res2
    )

    # 3. Final Head (applied to CLS token at index 0)
    # Final LayerNorm: 2 * embed_dim
    flops_final_ln = 2 * embed_dim
    # Linear classifier: 2 * embed_dim * num_classes
    flops_head_linear = 2 * embed_dim * num_classes
    flops_head = flops_final_ln + flops_head_linear

    # Total FLOPs for evaluating at specified depth
    flops_at_depth = flops_patch_embed + (depth * flops_per_block) + flops_head
    cumulative_flops = flops_at_depth  # In forward-to-depth evaluation

    return int(flops_at_depth), int(cumulative_flops)
