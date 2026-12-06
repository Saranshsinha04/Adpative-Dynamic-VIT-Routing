"""
Model definitions and GPU checkpoint/router bundle loader for:
  - PathMNIST-224 (9 classes, 211D router)
  - DermaMNIST-224 (7 classes, 209D router)
  - CIFAR-100 (100 classes, 302D router)
"""

from dataclasses import dataclass
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import timm
import torch
import torch.nn as nn

logger = logging.getLogger("skdr.models")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEPTHS = [2, 4, 6, 8, 10, 12]
INTERMEDIATE_DEPTHS = (2, 4, 6, 8, 10)


class SKDRMultiExitViT(nn.Module):
    def __init__(
        self,
        num_classes: int,
        exit_depths: Tuple[int, ...] = INTERMEDIATE_DEPTHS,
        model_name: str = "vit_tiny_patch16_224",
        pretrained: bool = False,
        shared_head: bool = False,
    ):
        super().__init__()
        self.shared_head = shared_head
        if pretrained:
            self.backbone = timm.create_model(model_name, pretrained=True)
        else:
            self.backbone = timm.create_model(
                model_name,
                pretrained=False,
                num_classes=num_classes,
            )
        self.embed_dim = self.backbone.embed_dim
        self.exit_depths = tuple(exit_depths)
        if not shared_head:
            self.exit_heads = nn.ModuleDict(
                {
                    str(d): nn.Sequential(
                        nn.LayerNorm(self.embed_dim),
                        nn.Linear(self.embed_dim, num_classes),
                    )
                    for d in self.exit_depths
                }
            )
        else:
            self.exit_heads = nn.ModuleDict()

    def prepare_tokens(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.patch_embed(x)
        if hasattr(self.backbone, "_pos_embed"):
            x = self.backbone._pos_embed(x)
        else:
            cls_tok = self.backbone.cls_token.expand(x.shape[0], -1, -1)
            x = self.backbone.pos_drop(torch.cat((cls_tok, x), dim=1) + self.backbone.pos_embed)
        if hasattr(self.backbone, "patch_drop"):
            x = self.backbone.patch_drop(x)
        if hasattr(self.backbone, "norm_pre"):
            x = self.backbone.norm_pre(x)
        return x

    def run_blocks(self, x: torch.Tensor, start_depth: int, end_depth: int) -> torch.Tensor:
        """Execute Transformer blocks in [start_depth, end_depth) (0-indexed block count)."""
        for idx in range(start_depth, end_depth):
            x = self.backbone.blocks[idx](x)
        return x

    def classify_at_depth(self, x: torch.Tensor, depth: int) -> torch.Tensor:
        """Exact notebook head call: intermediate heads use x[:, 0] directly; D12 or shared_head uses backbone.norm + forward_head."""
        if depth == 12 or self.shared_head:
            return self.backbone.forward_head(self.backbone.norm(x))
        return self.exit_heads[str(depth)](x[:, 0])


def build_surv_net(in_dim: int, num_depths: int = 6) -> nn.Sequential:
    """Rebuilds the bare nn.Sequential survival MLP matching saved router bundle keys (0.*, 1.*, 4.*, 5.*, 8.*)."""
    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(0.25),
        nn.Linear(256, 128),
        nn.LayerNorm(128),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(128, num_depths),
    )


@dataclass
class DomainBundle:
    key: str
    display_name: str
    description: str
    is_medical: bool
    model: SKDRMultiExitViT
    surv_net: nn.Sequential | None
    scaler_mean: torch.Tensor | None
    scaler_scale: torch.Tensor | None
    calibrators: List[Dict[str, Any]]
    presets: Dict[str, Dict[str, Any]]
    default_preset: str
    dynamic_threshold: float
    depths: List[int]
    flops: List[float]
    flops_map: Dict[int, float]
    router_mflops: float
    head_mflops: float
    class_names: List[str]
    malignant: Set[int]
    in_dim: int
    norm_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    norm_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def get_inference_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if os.environ.get("SKDR_ALLOW_CPU", "0") == "1":
        logger.warning("CUDA unavailable; falling back to CPU because SKDR_ALLOW_CPU=1 is set.")
        return torch.device("cpu")
    raise RuntimeError(
        "CUDA GPU is required for SKDR-ViT inference, but torch.cuda.is_available() is False. "
        "Ensure the CUDA PyTorch virtualenv is active, or set SKDR_ALLOW_CPU=1 to override."
    )


def _normalize_class_names(raw_class_names: Any, num_classes: int) -> List[str]:
    if isinstance(raw_class_names, dict):
        return [str(raw_class_names[i]) for i in range(num_classes)]
    if isinstance(raw_class_names, (list, tuple)):
        return [str(x) for x in raw_class_names]
    return [f"class_{i}" for i in range(num_classes)]


def _load_single_domain(
    *,
    key: str,
    display_name: str,
    description: str,
    is_medical: bool,
    ckpt_path: Path,
    bundle_path: Path,
    malignant: Set[int],
    dynamic_threshold: float,
    default_preset: str,
    extra_presets: Dict[str, Dict[str, Any]] | None,
    pop_center_mask: bool,
    device: torch.device,
) -> DomainBundle:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)

    raw_classes = bundle.get("class_names", ckpt.get("class_names"))
    num_classes = len(raw_classes)
    class_names = _normalize_class_names(raw_classes, num_classes)

    model = SKDRMultiExitViT(num_classes=num_classes)
    sd = dict(ckpt["model_state_dict"])
    if pop_center_mask:
        sd.pop("center_mask", None)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()

    # Load-time parity self-test: block-by-block D12 must match model.backbone(x) within atol=1e-4
    with torch.inference_mode():
        probe = torch.randn(2, 3, 224, 224, device=device, dtype=torch.float32)
        ref_logits = model.backbone(probe)
        toks = model.prepare_tokens(probe)
        toks = model.run_blocks(toks, 0, 12)
        step_logits = model.classify_at_depth(toks, 12)
        max_diff = float((ref_logits - step_logits).abs().max().item())
        if max_diff > 1e-4:
            raise RuntimeError(
                f"Block-by-block parity self-test failed for {key}: max_diff={max_diff:.6e} > 1e-4"
            )
        logger.info("Loaded %s on %s | parity self-test PASSED (max_diff=%.2e)", key, device, max_diff)

    scaler_mean_np = np.asarray(bundle["scaler_mean"], dtype=np.float32)
    scaler_scale_np = np.asarray(bundle["scaler_scale"], dtype=np.float32)
    in_dim = int(scaler_mean_np.shape[0])

    surv_net = build_surv_net(in_dim=in_dim, num_depths=len(DEPTHS))
    surv_net.load_state_dict(bundle["surv_net_state_dict"], strict=True)
    surv_net.to(device).eval()

    scaler_mean = torch.tensor(scaler_mean_np, dtype=torch.float32, device=device)
    scaler_scale = torch.tensor(scaler_scale_np, dtype=torch.float32, device=device)

    calibrators: List[Dict[str, Any]] = []
    for cal in bundle["calibrators"]:
        calibrators.append(
            {
                "depth": int(cal["depth"]),
                "mean": torch.tensor(np.asarray(cal["mean"], dtype=np.float32), dtype=torch.float32, device=device),
                "scale": torch.tensor(np.asarray(cal["scale"], dtype=np.float32), dtype=torch.float32, device=device),
                "coef": torch.tensor(np.asarray(cal["coef"], dtype=np.float32).reshape(-1), dtype=torch.float32, device=device),
                "intercept": torch.tensor(float(np.asarray(cal["intercept"]).reshape(-1)[0]), dtype=torch.float32, device=device),
            }
        )

    presets: Dict[str, Dict[str, Any]] = {}
    if extra_presets:
        for pname, pcfg in extra_presets.items():
            presets[pname] = {
                "tau": float(pcfg["tau"]),
                "gamma": float(pcfg["gamma"]),
                "mode": str(pcfg["mode"]),
                "source": str(pcfg["source"]),
            }
    for pname, pcfg in bundle["tuned_configs"].items():
        presets[str(pname)] = {
            "tau": float(pcfg["tau"]),
            "gamma": float(pcfg["gamma"]),
            "mode": str(pcfg["mode"]),
            "source": "router bundle (val-tuned)",
        }

    if default_preset not in presets:
        default_preset = next(iter(presets.keys()))

    flops_map_raw = bundle.get("flops_map", ckpt["flops_map"])
    flops_map = {int(k): float(v) for k, v in flops_map_raw.items()}
    depths = [int(d) for d in bundle.get("depths", DEPTHS)]
    flops = [flops_map[d] for d in depths]

    return DomainBundle(
        key=key,
        display_name=display_name,
        description=description,
        is_medical=is_medical,
        model=model,
        surv_net=surv_net,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        calibrators=calibrators,
        presets=presets,
        default_preset=default_preset,
        dynamic_threshold=dynamic_threshold,
        depths=depths,
        flops=flops,
        flops_map=flops_map,
        router_mflops=float(bundle["router_mflops"]),
        head_mflops=float(bundle["head_mflops"]),
        class_names=class_names,
        malignant=set(malignant),
        in_dim=in_dim,
    )


def _compute_vit_tiny_flops_map(num_classes: int) -> Tuple[Dict[int, float], float]:
    num_patches = (224 // 16) ** 2
    seq_len = num_patches + 1
    embed_dim = 192
    num_heads = 3
    head_dim = embed_dim // num_heads
    mlp_dim = 768
    flops_patch = 2 * (3 * 16 * 16) * embed_dim * num_patches
    flops_block = (
        6 * seq_len * embed_dim
        + 2 * seq_len * embed_dim * (3 * embed_dim)
        + 4 * num_heads * seq_len * head_dim * seq_len
        + 3 * num_heads * seq_len * seq_len
        + 2 * seq_len * embed_dim * embed_dim
        + 4 * seq_len * embed_dim * mlp_dim
        + seq_len * mlp_dim
    )
    flops_head = 2 * embed_dim + 2 * embed_dim * num_classes
    fmap = {d: round((flops_patch + d * flops_block + flops_head) / 1e6, 2) for d in DEPTHS}
    head_mflops = round(flops_head / 1e6, 4)
    return fmap, head_mflops


def _load_general_in21k_domain(device: torch.device) -> DomainBundle:
    from timm.data import ImageNetInfo

    info = ImageNetInfo("imagenet-21k")
    num_classes = len(info.label_names())
    class_names = [info.index_to_description(i).split(",")[0].strip() for i in range(num_classes)]

    model = SKDRMultiExitViT(
        num_classes=num_classes,
        model_name="vit_tiny_patch16_224.augreg_in21k",
        pretrained=True,
        shared_head=True,
    )
    model.to(device).eval()

    with torch.inference_mode():
        probe = torch.randn(2, 3, 224, 224, device=device, dtype=torch.float32)
        ref_logits = model.backbone(probe)
        toks = model.prepare_tokens(probe)
        toks = model.run_blocks(toks, 0, 12)
        step_logits = model.classify_at_depth(toks, 12)
        max_diff = float((ref_logits - step_logits).abs().max().item())
        if max_diff > 1e-4:
            raise RuntimeError(f"Parity self-test failed for general_in21k: max_diff={max_diff:.6e}")
        logger.info("Loaded general_in21k (21,843 classes) on %s | parity PASSED (max_diff=%.2e)", device, max_diff)

    cfg = model.backbone.pretrained_cfg
    norm_mean = tuple(float(v) for v in cfg.get("mean", (0.5, 0.5, 0.5)))
    norm_std = tuple(float(v) for v in cfg.get("std", (0.5, 0.5, 0.5)))
    flops_map, head_mflops = _compute_vit_tiny_flops_map(num_classes)

    presets = {
        "SKDR-ViT Balanced (Zero-Shot)": {
            "tau": 0.72,
            "gamma": 0.68,
            "mode": "adaptive_stride",
            "source": "zero-shot pretrained",
        },
        "SKDR-ViT High-Accuracy (Zero-Shot)": {
            "tau": 0.85,
            "gamma": 0.80,
            "mode": "penultimate",
            "source": "zero-shot pretrained",
        },
        "SKDR-ViT Fast (Zero-Shot)": {
            "tau": 0.58,
            "gamma": 0.55,
            "mode": "adaptive_stride",
            "source": "zero-shot pretrained",
        },
    }

    return DomainBundle(
        key="general_in21k",
        display_name="General Vision — Any Image (ImageNet-21K, 21,843 Classes)",
        description="General-purpose pretrained ViT-Tiny recognizing everyday objects, vehicles, animals, medical X-rays/radiographs, scenes, and more.",
        is_medical=False,
        model=model,
        surv_net=None,
        scaler_mean=None,
        scaler_scale=None,
        calibrators=[],
        presets=presets,
        default_preset="SKDR-ViT Balanced (Zero-Shot)",
        dynamic_threshold=0.45,
        depths=list(DEPTHS),
        flops=[flops_map[d] for d in DEPTHS],
        flops_map=flops_map,
        router_mflops=head_mflops,
        head_mflops=head_mflops,
        class_names=class_names,
        malignant=set(),
        in_dim=0,
        norm_mean=norm_mean,
        norm_std=norm_std,
    )


def load_all_domains(device: torch.device) -> Dict[str, DomainBundle]:
    domains: Dict[str, DomainBundle] = {}

    # 0. General-Purpose ImageNet-21K (21,843 classes — works on any image type including cars & X-rays)
    try:
        domains["general_in21k"] = _load_general_in21k_domain(device)
    except Exception as exc:
        logger.warning("Could not load general_in21k pretrained model: %s", exc)

    # 1. PathMNIST-224
    domains["pathmnist224"] = _load_single_domain(
        key="pathmnist224",
        display_name="PathMNIST-224 (Colon Cancer Histopathology)",
        description="9-class colorectal histopathology biopsy patches (CRC-VAL-HE-7K).",
        is_medical=True,
        ckpt_path=PROJECT_ROOT / "pathmnist224" / "skdr_distilled_vit_pathmnist224.pt",
        bundle_path=PROJECT_ROOT / "pathmnist224" / "skdr_router_bundle_pathmnist224.pt",
        malignant={7, 8},
        dynamic_threshold=0.85,
        default_preset="SKDR-ViT Clinical Ultra-Safe (dVal<=0.25%)",
        extra_presets=None,
        pop_center_mask=False,
        device=device,
    )

    # 2. DermaMNIST-224
    domains["dermamnist224"] = _load_single_domain(
        key="dermamnist224",
        display_name="DermaMNIST-224 (Skin Cancer Dermoscopy)",
        description="7-class HAM10000 dermoscopy lesions (including melanoma & basal cell carcinoma).",
        is_medical=True,
        ckpt_path=PROJECT_ROOT / "DermaMNIST-224" / "skdr_distilled_vit_dermamnist224.pt",
        bundle_path=PROJECT_ROOT / "DermaMNIST-224" / "skdr_router_bundle_dermamnist224.pt",
        malignant={0, 1, 4},
        dynamic_threshold=0.85,
        default_preset="SKDR-ViT Oncology Safe",
        extra_presets={
            "SKDR-ViT Oncology Safe": {
                "tau": 0.85,
                "gamma": 0.93,
                "mode": "adaptive_stride",
                "source": "paper operating point",
            },
            "SKDR-ViT High-Safety": {
                "tau": 0.75,
                "gamma": 0.85,
                "mode": "adaptive_stride",
                "source": "paper operating point",
            },
        },
        pop_center_mask=False,
        device=device,
    )

    # 3. CIFAR-100 (optional skip with warning if bundle missing)
    c100_ckpt = PROJECT_ROOT / "cifar 100_sdkr" / "skdr_distilled_vit_cifar100.pt"
    c100_bundle = PROJECT_ROOT / "cifar 100_sdkr" / "skdr_router_bundle_cifar100.pt"
    if c100_ckpt.exists() and c100_bundle.exists():
        domains["cifar100"] = _load_single_domain(
            key="cifar100",
            display_name="CIFAR-100 (100 Natural Object Classes)",
            description="100 fine-grained natural image classes upscaled to 224x224.",
            is_medical=False,
            ckpt_path=c100_ckpt,
            bundle_path=c100_bundle,
            malignant=set(),
            dynamic_threshold=0.80,
            default_preset="SKDR-ViT Balanced (dVal<=1.0%)",
            extra_presets=None,
            pop_center_mask=True,
            device=device,
        )
    else:
        logger.warning(
            "Skipping cifar100 domain: missing checkpoint (%s) or router bundle (%s). "
            "Run build_cifar100_router_bundle.py to generate it.",
            c100_ckpt,
            c100_bundle,
        )

    return domains
