"""
Reference Vision Transformer (ViT) implementation for CIFAR-10.
Supports explicit intermediate depth probing and efficient depth sweeps.
"""

from typing import List, Dict, Optional
import torch
import torch.nn as nn
try:
    from src.utils import compute_analytical_flops
except ImportError:
    from .utils import compute_analytical_flops



class PatchEmbedding(nn.Module):
    """
    2D Image to Patch Embedding via 2D Convolution.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (B, C, H, W) -> Output: (B, num_patches, embed_dim)
        B, C, H, W = x.shape
        assert (
            H == self.image_size and W == self.image_size
        ), f"Input image dimensions ({H}x{W}) do not match expected ({self.image_size}x{self.image_size})"
        x = self.proj(x)  # (B, embed_dim, H/patch_size, W/patch_size)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class Attention(nn.Module):
    """
    Standard Multi-Head Self-Attention.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
    ):
        super().__init__()
        assert (
            embed_dim % num_heads == 0
        ), f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=True)
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.proj_drop = nn.Dropout(projection_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]  # each: (B, num_heads, N, head_dim)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class MLP(nn.Module):
    """
    Two-layer Feed-Forward Network with GELU activation.
    """

    def __init__(
        self,
        in_features: int = 192,
        hidden_features: int = 768,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class TransformerBlock(nn.Module):
    """
    Standard Pre-LayerNorm Transformer Block.
    """

    def __init__(
        self,
        embed_dim: int = 192,
        num_heads: int = 3,
        mlp_dim: int = 768,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.attn = Attention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            attention_dropout=attention_dropout,
            projection_dropout=dropout,
        )
        self.norm2 = nn.LayerNorm(embed_dim, eps=1e-5)
        self.mlp = MLP(
            in_features=embed_dim,
            hidden_features=mlp_dim,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class ReferenceViT(nn.Module):
    """
    Fixed Reference Vision Transformer designed for CIFAR-10.
    Provides explicit block-by-block execution and intermediate depth probing.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
        num_blocks: int = 10,
        num_heads: int = 3,
        mlp_dim: int = 768,
        dropout: float = 0.0,
        attention_dropout: float = 0.0,
        num_classes: int = 10,
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.num_classes = num_classes

        # 1. Patch Embedding
        self.patch_embed = PatchEmbedding(
            image_size=image_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # 2. CLS Token and Positional Embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        # 3. Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_dim=mlp_dim,
                dropout=dropout,
                attention_dropout=attention_dropout,
            )
            for _ in range(num_blocks)
        ])

        # 4. Final Classification Head
        self.norm = nn.LayerNorm(embed_dim, eps=1e-5)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights following ViT best practices."""
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        Embed patches, prepend CLS token, and add positional embeddings.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Token tensor of shape (B, N, D) where N = 65, D = 192.
        """
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, 64, 192)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, 192)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 65, 192)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        return x

    def classify_from_representation(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract the CLS token from a representation sequence, apply final
        normalization, and compute classification logits.

        Args:
            x: Tensor of shape (B, N, D).

        Returns:
            Logits of shape (B, num_classes).
        """
        cls_rep = x[:, 0]  # (B, D)
        normed_cls = self.norm(cls_rep)  # (B, D)
        logits = self.head(normed_cls)  # (B, num_classes)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Standard forward pass through all 10 blocks.

        Args:
            x: Input image tensor (B, 3, 32, 32).

        Returns:
            Logits of shape (B, 10).
        """
        x = self.prepare_tokens(x)
        for block in self.blocks:
            x = block(x)
        return self.classify_from_representation(x)

    def forward_features_to_depth(self, x: torch.Tensor, depth: int) -> torch.Tensor:
        """
        Forward pass executing only up to the specified block depth,
        returning the CLS token representation (without classification head).

        Args:
            x: Input image tensor (B, 3, 32, 32).
            depth: Number of Transformer blocks to execute (1 to num_blocks).

        Returns:
            CLS feature representation tensor of shape (B, embed_dim).
        """
        assert 1 <= depth <= self.num_blocks, f"Depth {depth} must be between 1 and {self.num_blocks}"
        x = self.prepare_tokens(x)
        for i in range(depth):
            x = self.blocks[i](x)
        return x[:, 0]

    def forward_to_depth(self, x: torch.Tensor, depth: int) -> torch.Tensor:

        """
        Forward pass executing only up to the specified block depth.

        Args:
            x: Input image tensor (B, 3, 32, 32).
            depth: Number of Transformer blocks to execute (1 to num_blocks).

        Returns:
            Logits of shape (B, 10) produced at that depth.
        """
        assert (
            1 <= depth <= self.num_blocks
        ), f"Depth {depth} must be between 1 and {self.num_blocks}"
        x = self.prepare_tokens(x)
        for i in range(depth):
            x = self.blocks[i](x)
        return self.classify_from_representation(x)

    def forward_intermediate_depths(
        self, x: torch.Tensor, depths: List[int]
    ) -> Dict[int, torch.Tensor]:
        """
        Single-pass sequential execution that records intermediate logits
        at every requested depth without redundant computation.

        Args:
            x: Input image tensor (B, 3, 32, 32).
            depths: Sorted list of depths to evaluate, e.g. [2, 4, 6, 8, 10].

        Returns:
            Dictionary mapping depth -> logits tensor (B, 10).
        """
        max_depth = max(depths)
        assert (
            max_depth <= self.num_blocks
        ), f"Requested depth {max_depth} exceeds total blocks {self.num_blocks}"
        depth_set = set(depths)
        outputs: Dict[int, torch.Tensor] = {}

        x = self.prepare_tokens(x)
        for block_idx, block in enumerate(self.blocks, start=1):
            x = block(x)
            if block_idx in depth_set:
                outputs[block_idx] = self.classify_from_representation(x)
            if block_idx >= max_depth:
                break

        return outputs

    def get_flops_for_depth(self, depth: int) -> int:
        """Return analytical FLOP count for evaluation at depth."""
        flops, _ = compute_analytical_flops(
            image_size=self.image_size,
            patch_size=self.patch_size,
            in_channels=3,
            embed_dim=self.embed_dim,
            num_heads=self.num_heads,
            mlp_dim=self.mlp_dim,
            num_classes=self.num_classes,
            depth=depth,
        )
        return flops
