"""
True block-by-block GPU inference executors for:
  1. Standard ViT (Fixed 12 blocks)
  2. Dynamic ViT (Sequential confidence-thresholded early exit)
  3. SKDR-ViT (Our Model: Depth-2 Survival Curve -> Speculative Jump -> Calibrated Verification -> Zero-Waste Course Correction)

Includes 5-level progressive Test-Time Augmentation (TTA) + threshold escalation for reprocessing.
"""

from contextlib import contextmanager
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from app.models import DomainBundle

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_BASE_EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

_TO_NORM_TENSOR = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

REFINEMENT_LEVELS: Dict[int, Dict[str, Any]] = {
    0: {
        "label": "Initial Single-Pass GPU Inference",
        "dyn_delta": 0.0,
        "tau_delta": 0.0,
        "gamma_delta": 0.0,
        "min_depth": None,
        "force_d12": False,
    },
    1: {
        "label": "Reprocessed (1/5) — 2-View H-Flip TTA + Stricter Reliability",
        "dyn_delta": 0.04,
        "tau_delta": 0.0,
        "gamma_delta": 0.03,
        "min_depth": None,
        "force_d12": False,
    },
    2: {
        "label": "Reprocessed (2/5) — 4-View Dihedral TTA + Escalated Depth Verification",
        "dyn_delta": 0.08,
        "tau_delta": 0.05,
        "gamma_delta": 0.06,
        "min_depth": None,
        "force_d12": False,
    },
    3: {
        "label": "Reprocessed (3/5) — 4-View Multi-Scale Crop TTA + Deep Min-Depth (D6)",
        "dyn_delta": 0.10,
        "tau_delta": 0.08,
        "gamma_delta": 0.09,
        "min_depth": 6,
        "force_d12": False,
    },
    4: {
        "label": "Reprocessed (4/5) — 6-View Dihedral TTA + Conservative Routing (D8)",
        "dyn_delta": 0.12,
        "tau_delta": 0.0,
        "gamma_delta": 0.10,
        "min_depth": 8,
        "force_d12": False,
    },
    5: {
        "label": "Reprocessed (5/5) — 8-View Full Dihedral TTA + Full-Depth Verification (Final Cap)",
        "dyn_delta": 0.0,
        "tau_delta": 0.0,
        "gamma_delta": 0.0,
        "min_depth": 12,
        "force_d12": True,
    },
}


def _build_transforms(
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
):
    base = transforms.Compose(
        [
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    to_norm = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return base, to_norm


def preprocess(
    pil_img: Image.Image,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    base, _ = _build_transforms(mean, std)
    return base(pil_img.convert("RGB"))


def _resize_center_crop(pil_img: Image.Image, resize_dim: int, crop_dim: int = 224) -> Image.Image:
    resized = pil_img.resize((resize_dim, resize_dim), Image.Resampling.BICUBIC)
    left = (resize_dim - crop_dim) // 2
    top = (resize_dim - crop_dim) // 2
    return resized.crop((left, top, left + crop_dim, top + crop_dim))


def make_views(
    pil_img: Image.Image,
    attempt: int,
    mean: Tuple[float, float, float] = IMAGENET_MEAN,
    std: Tuple[float, float, float] = IMAGENET_STD,
) -> torch.Tensor:
    """Build stacked (V, 3, 224, 224) float32 tensor for progressive TTA attempt 0..5."""
    base, to_norm = _build_transforms(mean, std)
    rgb = pil_img.convert("RGB")
    if attempt <= 0:
        return base(rgb).unsqueeze(0)

    if attempt == 1:
        imgs = [rgb, ImageOps.mirror(rgb)]
        return torch.stack([base(im) for im in imgs], dim=0)

    if attempt == 2:
        imgs = [
            rgb,
            ImageOps.mirror(rgb),
            ImageOps.flip(rgb),
            rgb.transpose(Image.Transpose.ROTATE_90),
        ]
        return torch.stack([base(im) for im in imgs], dim=0)

    if attempt == 3:
        c256 = _resize_center_crop(rgb, 256, 224)
        c288 = _resize_center_crop(rgb, 288, 224)
        imgs = [c256, ImageOps.mirror(c256), c288, ImageOps.mirror(c288)]
        return torch.stack([to_norm(im) for im in imgs], dim=0)

    if attempt == 4:
        imgs = [
            rgb,
            ImageOps.mirror(rgb),
            ImageOps.flip(rgb),
            rgb.transpose(Image.Transpose.ROTATE_90),
            rgb.transpose(Image.Transpose.ROTATE_180),
            rgb.transpose(Image.Transpose.ROTATE_270),
        ]
        return torch.stack([base(im) for im in imgs], dim=0)

    # Attempt >= 5: 8 full dihedral views
    rots = [
        rgb,
        rgb.transpose(Image.Transpose.ROTATE_90),
        rgb.transpose(Image.Transpose.ROTATE_180),
        rgb.transpose(Image.Transpose.ROTATE_270),
    ]
    imgs = rots + [ImageOps.mirror(im) for im in rots]
    return torch.stack([base(im) for im in imgs], dim=0)


@contextmanager
def timed_gpu(device: torch.device):
    result = {"ms": 0.0}
    if device.type == "cuda":
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(device)
        start_ev.record()
        yield result
        end_ev.record()
        torch.cuda.synchronize(device)
        result["ms"] = round(float(start_ev.elapsed_time(end_ev)), 3)
    else:
        t0 = time.perf_counter()
        yield result
        result["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)


def _prob_stats(mean_probs: torch.Tensor) -> Tuple[float, float, float, float]:
    """Return (top1, top2, margin, entropy) from 1D probability vector."""
    sp, _ = torch.sort(mean_probs)
    top1 = float(sp[-1].item())
    top2 = float(sp[-2].item())
    margin = top1 - top2
    entropy = float(-(mean_probs * torch.log(mean_probs.clamp(min=1e-12))).sum().item())
    return top1, top2, margin, entropy


def _build_router_features(cls_d2: torch.Tensor, logits_d2: torch.Tensor) -> torch.Tensor:
    """
    Batched exact Depth-2 feature vector on GPU:
      concat([cls_d2 (V, 192), logits_d2 (V, C), unc_10d (V, 10)])
    Exact unc_10d order:
      [top1, entropy, margin, top2, top5_sum, top1_logit, logit_margin, logsumexp, ||cls||_2, ||logits||_2]
    """
    probs_d2 = F.softmax(logits_d2, dim=-1)
    sp, _ = torch.sort(probs_d2, dim=-1)
    sl, _ = torch.sort(logits_d2, dim=-1)

    top1 = sp[:, -1]
    top2 = sp[:, -2]
    margin = top1 - top2
    entropy = -(probs_d2 * torch.log(probs_d2.clamp(min=1e-12))).sum(dim=-1)
    top5_sum = sp[:, -5:].sum(dim=-1)
    top1_logit = sl[:, -1]
    logit_margin = sl[:, -1] - sl[:, -2]
    energy = torch.logsumexp(logits_d2, dim=-1)
    cls_norm = torch.linalg.vector_norm(cls_d2, ord=2, dim=-1)
    log_norm = torch.linalg.vector_norm(logits_d2, ord=2, dim=-1)

    unc_10d = torch.stack(
        [top1, entropy, margin, top2, top5_sum, top1_logit, logit_margin, energy, cls_norm, log_norm],
        dim=-1,
    )
    return torch.cat([cls_d2, logits_d2, unc_10d], dim=-1)


def _calibrated_reliability(bundle: DomainBundle, depth_idx: int, mean_probs: torch.Tensor) -> float:
    """Per-depth logistic calibrator R_j([top1_conf, margin, entropy]) -> P(correct), or zero-shot reliability for pretrained general models."""
    top1, _, margin, entropy = _prob_stats(mean_probs)
    if not bundle.calibrators:
        # Zero-shot reliability for large-vocabulary pretrained ViT (e.g. ImageNet-21K)
        max_ent = float(torch.log(torch.tensor(float(max(2, len(bundle.class_names))))).item())
        norm_ent = min(1.0, max(0.0, entropy / max(max_ent, 1e-6)))
        rel_margin = margin / max(top1, 1e-6)
        score = 0.45 * (1.0 - norm_ent) + 0.35 * rel_margin + 0.20 * min(1.0, top1 * 2.5)
        return float(min(0.99, max(0.01, score)))
    if depth_idx >= len(bundle.calibrators):
        return 1.0
    cal = bundle.calibrators[depth_idx]
    feat = torch.tensor([top1, margin, entropy], dtype=torch.float32, device=cal["mean"].device)
    z = (feat - cal["mean"]) / cal["scale"]
    logit = torch.dot(z, cal["coef"]) + cal["intercept"]
    return float(torch.sigmoid(logit).item())


def _format_prediction_payload(
    *,
    model_key: str,
    bundle: DomainBundle,
    mean_probs: torch.Tensor,
    executed_mflops: float,
    standard_mflops: float,
    blocks_executed: int,
    gpu_latency_ms: float,
    num_views: int,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    top1, _, margin, entropy = _prob_stats(mean_probs)
    k = min(3, len(bundle.class_names))
    top_vals, top_idxs = torch.topk(mean_probs, k=k)
    pred_idx = int(top_idxs[0].item())

    top_k = [
        {"label": bundle.class_names[int(idx.item())], "class_id": int(idx.item()), "prob": round(float(val.item()), 4)}
        for val, idx in zip(top_vals, top_idxs)
    ]

    raw_saved_mflops = standard_mflops - executed_mflops
    flops_saved_mflops = round(max(0.0, raw_saved_mflops), 2)
    flops_saved_pct = round(max(0.0, (1.0 - executed_mflops / standard_mflops) * 100.0), 2) if standard_mflops > 0 else 0.0

    metrics: Dict[str, Any] = {
        "executed_mflops": round(executed_mflops, 2),
        "standard_mflops": round(standard_mflops, 2),
        "flops_saved_mflops": flops_saved_mflops,
        "flops_saved_pct": flops_saved_pct,
        "blocks_executed": int(blocks_executed),
        "total_blocks": 12,
        "gpu_latency_ms": gpu_latency_ms,
        "speedup_vs_standard": 1.0,
        "top1_confidence": round(top1, 4),
        "margin": round(margin, 4),
        "entropy": round(entropy, 4),
        "num_views": int(num_views),
    }
    if extra_metrics:
        metrics.update(extra_metrics)

    return {
        "model": model_key,
        "prediction": bundle.class_names[pred_idx],
        "class_id": pred_idx,
        "confidence": round(top1, 4),
        "is_malignant": (pred_idx in bundle.malignant) if bundle.is_medical else None,
        "top_k": top_k,
        "metrics": metrics,
    }


@torch.inference_mode()
def run_standard(bundle: DomainBundle, views_gpu: torch.Tensor) -> Dict[str, Any]:
    device = views_gpu.device
    num_views = int(views_gpu.shape[0])
    with timed_gpu(device) as timer:
        x = bundle.model.prepare_tokens(views_gpu)
        x = bundle.model.run_blocks(x, 0, 12)
        logits = bundle.model.classify_at_depth(x, 12)
        mean_probs = F.softmax(logits, dim=-1).mean(dim=0)

    std_mflops = num_views * bundle.flops_map[12]
    return _format_prediction_payload(
        model_key="standard",
        bundle=bundle,
        mean_probs=mean_probs,
        executed_mflops=std_mflops,
        standard_mflops=std_mflops,
        blocks_executed=12,
        gpu_latency_ms=timer["ms"],
        num_views=num_views,
    )


@torch.inference_mode()
def run_dynamic(
    bundle: DomainBundle,
    views_gpu: torch.Tensor,
    threshold: float,
    min_depth: Optional[int] = None,
    force_d12: bool = False,
) -> Dict[str, Any]:
    device = views_gpu.device
    num_views = int(views_gpu.shape[0])
    checked_depths: List[int] = []
    confidence_trace: List[Dict[str, Any]] = []
    exit_depth = 12
    mean_probs: Optional[torch.Tensor] = None

    with timed_gpu(device) as timer:
        x = bundle.model.prepare_tokens(views_gpu)
        if force_d12:
            x = bundle.model.run_blocks(x, 0, 12)
            logits = bundle.model.classify_at_depth(x, 12)
            mean_probs = F.softmax(logits, dim=-1).mean(dim=0)
            top1, _, _, _ = _prob_stats(mean_probs)
            checked_depths.append(12)
            confidence_trace.append({"depth": 12, "confidence": round(top1, 4)})
            exit_depth = 12
        else:
            prev_depth = 0
            for d in bundle.depths:
                x = bundle.model.run_blocks(x, prev_depth, d)
                prev_depth = d
                if min_depth is not None and d < min_depth:
                    continue
                logits = bundle.model.classify_at_depth(x, d)
                probs = F.softmax(logits, dim=-1).mean(dim=0)
                top1, _, _, _ = _prob_stats(probs)
                checked_depths.append(d)
                confidence_trace.append({"depth": d, "confidence": round(top1, 4)})
                mean_probs = probs
                exit_depth = d
                if d == 12 or top1 >= threshold:
                    break

    assert mean_probs is not None
    rejected_checks = sum(1 for cd in checked_depths if cd < exit_depth)
    per_view_cost = bundle.flops_map[exit_depth] + rejected_checks * bundle.head_mflops
    executed_mflops = num_views * per_view_cost
    std_mflops = num_views * bundle.flops_map[12]

    return _format_prediction_payload(
        model_key="dynamic",
        bundle=bundle,
        mean_probs=mean_probs,
        executed_mflops=executed_mflops,
        standard_mflops=std_mflops,
        blocks_executed=exit_depth,
        gpu_latency_ms=timer["ms"],
        num_views=num_views,
        extra_metrics={
            "exit_depth": exit_depth,
            "checked_depths": checked_depths,
            "confidence_trace": confidence_trace,
            "rejected_head_checks": rejected_checks,
            "confidence_threshold": round(threshold, 4),
            "head_mflops": bundle.head_mflops,
        },
    )


@torch.inference_mode()
def run_skdr(
    bundle: DomainBundle,
    views_gpu: torch.Tensor,
    tau: float,
    gamma: float,
    mode: str = "adaptive_stride",
    min_depth: Optional[int] = None,
    force_d12: bool = False,
) -> Dict[str, Any]:
    device = views_gpu.device
    num_views = int(views_gpu.shape[0])
    k = len(bundle.depths)

    with timed_gpu(device) as timer:
        # Step 1: Always run blocks 1..2 (Depth 2)
        x = bundle.model.prepare_tokens(views_gpu)
        x = bundle.model.run_blocks(x, 0, 2)
        cls_d2 = x[:, 0]
        logits_d2 = bundle.model.classify_at_depth(x, 2)

        # Depth-2 Survival Router on GPU (trained MLP or zero-shot estimator for pretrained general ViT)
        if bundle.surv_net is not None and bundle.scaler_mean is not None and bundle.scaler_scale is not None:
            x_feat = _build_router_features(cls_d2, logits_d2)
            x_scaled = (x_feat - bundle.scaler_mean) / bundle.scaler_scale
            surv_probs_batch = torch.sigmoid(bundle.surv_net(x_scaled))  # (V, K)
            surv_mean = surv_probs_batch.mean(dim=0)  # (K,)
            surv_list = [round(float(v.item()), 4) for v in surv_mean]
        else:
            mean_probs_d2 = F.softmax(logits_d2, dim=-1).mean(dim=0)
            p1, _, _, ent = _prob_stats(mean_probs_d2)
            max_ent = float(torch.log(torch.tensor(float(max(2, len(bundle.class_names))))).item())
            h_norm = min(1.0, max(0.0, ent / max(max_ent, 1e-6)))
            shift = 0.22 * (1.0 - h_norm) + 0.15 * p1 - 0.10
            base_prior = [0.12, 0.25, 0.52, 0.78, 0.93, 1.00]
            surv_list = []
            prev_s = 0.02
            for idx_p, bp in enumerate(base_prior):
                if idx_p == len(base_prior) - 1:
                    val = 1.0
                else:
                    val = max(prev_s, min(0.99, bp + shift))
                prev_s = val
                surv_list.append(round(val, 4))
            surv_mean = torch.tensor(surv_list, dtype=torch.float32, device=device)

        # Step 2: Upfront speculative jump target d1_idx
        if force_d12:
            d1_idx = k - 1
        else:
            d1_idx = k - 1
            for j in range(k - 2, -1, -1):
                if float(surv_mean[j].item()) >= tau:
                    d1_idx = j
            if min_depth is not None and min_depth in bundle.depths:
                d1_idx = max(d1_idx, bundle.depths.index(min_depth))

        d1_depth = bundle.depths[d1_idx]

        # Jump straight from Depth 2 to d1_depth (ZERO intermediate heads evaluated!)
        cur_depth = 2
        if d1_depth > cur_depth:
            x = bundle.model.run_blocks(x, cur_depth, d1_depth)
            cur_depth = d1_depth

        logits_d1 = logits_d2 if d1_depth == 2 else bundle.model.classify_at_depth(x, d1_depth)
        mean_probs_d1 = F.softmax(logits_d1, dim=-1).mean(dim=0)

        # Step 3: 1-Bit Calibrated Reliability Check at d1
        if d1_idx == k - 1:
            rel_d1 = 1.0
            hit1 = True
        else:
            rel_d1 = _calibrated_reliability(bundle, d1_idx, mean_probs_d1)
            hit1 = rel_d1 >= gamma

        # Step 4: Zero-Waste Course Correction on Speculation Miss
        hit2 = True
        final_idx = d1_idx
        final_probs = mean_probs_d1
        course_corrected = False

        if not hit1:
            course_corrected = True
            if mode == "adaptive_stride":
                d2_idx = min(d1_idx + 2, k - 1)
            elif mode == "next_step":
                d2_idx = min(d1_idx + 1, k - 1)
            else:
                d2_idx = min(max(d1_idx + 1, k - 2), k - 1)

            d2_depth = bundle.depths[d2_idx]
            if d2_depth > cur_depth:
                x = bundle.model.run_blocks(x, cur_depth, d2_depth)
                cur_depth = d2_depth

            logits_d2_jump = bundle.model.classify_at_depth(x, d2_depth)
            mean_probs_d2 = F.softmax(logits_d2_jump, dim=-1).mean(dim=0)

            if d2_idx == k - 1:
                hit2 = True
                final_idx = d2_idx
                final_probs = mean_probs_d2
            else:
                rel_d2 = _calibrated_reliability(bundle, d2_idx, mean_probs_d2)
                hit2 = rel_d2 >= gamma
                if hit2:
                    final_idx = d2_idx
                    final_probs = mean_probs_d2
                else:
                    x = bundle.model.run_blocks(x, cur_depth, 12)
                    logits_d12 = bundle.model.classify_at_depth(x, 12)
                    final_probs = F.softmax(logits_d12, dim=-1).mean(dim=0)
                    final_idx = k - 1

    final_depth = bundle.depths[final_idx]
    failed_checks = int(not hit1) + int((not hit1) and (not hit2))
    per_view_cost = bundle.flops_map[final_depth] + bundle.router_mflops + (failed_checks * bundle.head_mflops)
    executed_mflops = num_views * per_view_cost
    std_mflops = num_views * bundle.flops_map[12]

    survival_curve = [
        {"depth": d, "prob": p}
        for d, p in zip(bundle.depths, surv_list)
    ]

    return _format_prediction_payload(
        model_key="skdr",
        bundle=bundle,
        mean_probs=final_probs,
        executed_mflops=executed_mflops,
        standard_mflops=std_mflops,
        blocks_executed=final_depth,
        gpu_latency_ms=timer["ms"],
        num_views=num_views,
        extra_metrics={
            "speculated_depth": d1_depth,
            "final_depth": final_depth,
            "speculative_hit": bool(hit1),
            "course_corrected": bool(course_corrected),
            "failed_checks": failed_checks,
            "survival_curve": survival_curve,
            "calibrated_reliability": round(rel_d1, 4),
            "tau": round(tau, 4),
            "gamma": round(gamma, 4),
            "mode": mode,
            "router_mflops": bundle.router_mflops,
            "head_mflops": bundle.head_mflops,
        },
    )


def run_comparison(
    bundle: DomainBundle,
    pil_img: Image.Image,
    preset_name: Optional[str],
    attempt: int,
    models: Optional[Sequence[str]] = None,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[str, Dict[str, Any]], str, str]:
    """
    Execute requested subset (default: all three) of ['standard', 'dynamic', 'skdr'] on GPU.
    Returns (results_dict, resolved_preset_name, refinement_mode_label).
    """
    dev = device if device is not None else next(bundle.model.parameters()).device
    resolved_preset = preset_name if (preset_name and preset_name in bundle.presets) else bundle.default_preset
    preset_cfg = bundle.presets[resolved_preset]

    lvl_idx = max(0, min(5, int(attempt)))
    lvl = REFINEMENT_LEVELS[lvl_idx]

    dyn_theta = min(0.99, bundle.dynamic_threshold + lvl["dyn_delta"])
    skdr_tau = min(0.99, preset_cfg["tau"] + lvl["tau_delta"])
    skdr_gamma = min(0.99, preset_cfg["gamma"] + lvl["gamma_delta"])
    skdr_mode = preset_cfg["mode"]
    min_depth = lvl["min_depth"]
    force_d12 = lvl["force_d12"]

    target_models = list(models) if models else ["standard", "dynamic", "skdr"]
    views_gpu = make_views(pil_img, lvl_idx, mean=bundle.norm_mean, std=bundle.norm_std).to(dev, non_blocking=True)

    results: Dict[str, Dict[str, Any]] = {}
    if "standard" in target_models:
        results["standard"] = run_standard(bundle, views_gpu)
    if "dynamic" in target_models:
        results["dynamic"] = run_dynamic(
            bundle,
            views_gpu,
            threshold=dyn_theta,
            min_depth=min_depth,
            force_d12=force_d12,
        )
    if "skdr" in target_models:
        results["skdr"] = run_skdr(
            bundle,
            views_gpu,
            tau=skdr_tau,
            gamma=skdr_gamma,
            mode=skdr_mode,
            min_depth=min_depth,
            force_d12=force_d12,
        )

    # Compute wall-clock GPU speedup vs Standard when standard is present
    if "standard" in results:
        std_ms = max(float(results["standard"]["metrics"]["gpu_latency_ms"]), 1e-3)
        for mkey, payload in results.items():
            lat = max(float(payload["metrics"]["gpu_latency_ms"]), 1e-3)
            payload["metrics"]["speedup_vs_standard"] = round(std_ms / lat, 2)

    return results, resolved_preset, lvl["label"]
