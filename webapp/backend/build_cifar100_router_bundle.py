"""
Build and cache the CIFAR-100 302D SKDR Router Bundle (`skdr_router_bundle_cifar100.pt`)
using the exact same schema as the PathMNIST-224 and DermaMNIST-224 router bundles.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.estimators.skdr import (  # noqa: E402
    DepthReliabilityCalibrator,
    SpeculativeDepthRouter,
    SurvivalDepthEstimator,
)

DEPTHS = [2, 4, 6, 8, 10, 12]
SEED = 42

CIFAR100_FINE_LABELS = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]
assert len(CIFAR100_FINE_LABELS) == 100
assert CIFAR100_FINE_LABELS == sorted(CIFAR100_FINE_LABELS)


def build_bundle() -> Path:
    sdkr_dir = PROJECT_ROOT / "cifar 100_sdkr"
    ckpt_path = sdkr_dir / "skdr_distilled_vit_cifar100.pt"
    feat_path = sdkr_dir / "skdr_kinematic_features_depth2.pt"
    prof_path = sdkr_dir / "skdr_computational_profiles.parquet"
    out_path = sdkr_dir / "skdr_router_bundle_cifar100.pt"

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    flops_map = {int(k): float(v) for k, v in ckpt["flops_map"].items()}
    flops_arr = np.array([flops_map[d] for d in DEPTHS], dtype=np.float64)

    feats = torch.load(feat_path, map_location="cpu", weights_only=False)
    cls_d2 = feats["cls_tokens"].numpy().astype(np.float32)
    log_d2 = feats["early_logits"].numpy().astype(np.float32)
    n_samples = cls_d2.shape[0]
    assert cls_d2.shape == (n_samples, 192)
    assert log_d2.shape == (n_samples, 100)

    # Exact unc_10d construction matching training/eval notebooks
    shifted = log_d2 - np.max(log_d2, axis=1, keepdims=True)
    exp_s = np.exp(shifted)
    probs_d2 = exp_s / np.sum(exp_s, axis=1, keepdims=True)
    sp = np.sort(probs_d2, axis=1)
    sl = np.sort(log_d2, axis=1)
    top1_d2 = sp[:, -1]
    entr_d2 = -np.sum(probs_d2 * np.log(np.clip(probs_d2, 1e-12, 1.0)), axis=1)
    marg_d2 = sp[:, -1] - sp[:, -2]

    unc_10d = np.column_stack([
        top1_d2,
        entr_d2,
        marg_d2,
        sp[:, -2],
        np.sum(sp[:, -5:], axis=1),
        sl[:, -1],
        sl[:, -1] - sl[:, -2],
        logsumexp(log_d2, axis=1),
        np.linalg.norm(cls_d2, axis=1),
        np.linalg.norm(log_d2, axis=1),
    ]).astype(np.float32)

    X_302 = np.hstack([cls_d2, log_d2, unc_10d]).astype(np.float32)
    assert X_302.shape == (n_samples, 302)

    df = pd.read_parquet(prof_path)
    df = df.sort_values(["dataset_index", "depth"]).reset_index(drop=True)
    k = len(DEPTHS)
    assert len(df) == n_samples * k

    t1_mat = df["top1_confidence"].to_numpy(dtype=np.float32).reshape(n_samples, k)
    marg_mat = df["prediction_margin"].to_numpy(dtype=np.float32).reshape(n_samples, k)
    entr_mat = df["entropy"].to_numpy(dtype=np.float32).reshape(n_samples, k)
    corr_mat = df["correct"].to_numpy(dtype=np.int32).reshape(n_samples, k)
    true_cls = df[df["depth"] == DEPTHS[0]]["true_class"].to_numpy(dtype=np.int32)
    assert len(true_cls) == n_samples

    # Notebook stratified 70 / 15 / 15 split
    idx_all = np.arange(n_samples)
    tr_idx, tmp_idx = train_test_split(idx_all, test_size=0.30, stratify=true_cls, random_state=SEED)
    va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, stratify=true_cls[tmp_idx], random_state=SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Building CIFAR-100 302D SKDR router bundle on {device} (tr={len(tr_idx)}, va={len(va_idx)}, te={len(te_idx)})...")

    est = SurvivalDepthEstimator(
        allowed_depths=DEPTHS,
        in_dim=302,
        epochs=45,
        lr=1e-3,
        weight_decay=2e-2,
        batch_size=256,
        seed=SEED,
        device=device,
    )
    est.fit(X_302[tr_idx], corr_mat[tr_idx], val_data=(X_302[va_idx], corr_mat[va_idx]))

    cal = DepthReliabilityCalibrator(allowed_depths=DEPTHS, seed=SEED)
    cal.fit(t1_mat[tr_idx], marg_mat[tr_idx], entr_mat[tr_idx], corr_mat[tr_idx])

    surv_va = est.predict_survival(X_302[va_idx])
    surv_te = est.predict_survival(X_302[te_idx])
    rel_va = cal.predict_reliability(t1_mat[va_idx], marg_mat[va_idx], entr_mat[va_idx])
    rel_te = cal.predict_reliability(t1_mat[te_idx], marg_mat[te_idx], entr_mat[te_idx])

    # Honest analytical overhead (Decision 1)
    head_mflops = round((2 * 192 + 2 * 192 * 100) / 1e6, 4)
    router_mflops = round(2 * (302 * 256 + 256 * 128 + 128 * k) / 1e6 + head_mflops, 4)
    print(f"Honest overhead: router_mflops={router_mflops}, head_mflops={head_mflops}")

    router = SpeculativeDepthRouter(
        allowed_depths=DEPTHS,
        flops_arr=flops_arr,
        router_mflops=router_mflops,
        head_mflops=head_mflops,
    )

    budgets = [
        ("SKDR-ViT Zero-Drop (dVal<=0.0%)", 0.0),
        ("SKDR-ViT Strict (dVal<=0.5%)", 0.5),
        ("SKDR-ViT Balanced (dVal<=1.0%)", 1.0),
        ("SKDR-ViT Mid-Fast (dVal<=1.5%)", 1.5),
        ("SKDR-ViT Fast (dVal<=2.0%)", 2.0),
        ("SKDR-ViT Ultra-Fast (dVal<=3.0%)", 3.0),
    ]

    rows_te = np.arange(len(te_idx))
    full_d12_acc_te = float(np.mean(corr_mat[te_idx, k - 1]) * 100.0)
    full_mflops = float(flops_arr[k - 1])
    print(f"Static Distilled D12 Test Top-1 Accuracy (N={len(te_idx)}): {full_d12_acc_te:.2f}%")

    tuned_configs = {}
    test_metrics = {}

    for label, max_drop in budgets:
        tau, gamma, val_stats = router.tune_for_accuracy_budget(
            surv_va,
            rel_va,
            corr_mat[va_idx],
            max_acc_drop_pct=max_drop,
            fallback_modes=["penultimate", "adaptive_stride"],
        )
        mode = val_stats["fallback_mode"]
        tuned_configs[label] = {"tau": tau, "gamma": gamma, "mode": mode}

        out_te = router.route(surv_te, rel_te, tau=tau, gamma=gamma, fallback_mode=mode)
        te_acc = float(np.mean(corr_mat[te_idx][rows_te, out_te["final_idx"]]) * 100.0)
        te_saved = float((1.0 - np.mean(out_te["total_mflops"]) / full_mflops) * 100.0)
        te_avg_blocks = float(np.mean(out_te["final_depths"]))
        te_hit_rate = float(np.mean(out_te["hit1"]) * 100.0)
        test_metrics[label] = {
            "top1_acc_pct": round(te_acc, 2),
            "delta_vs_d12_pct": round(te_acc - full_d12_acc_te, 2),
            "flops_saved_pct": round(te_saved, 2),
            "avg_blocks": round(te_avg_blocks, 2),
            "spec_hit_rate_pct": round(te_hit_rate, 2),
            "tau": tau,
            "gamma": gamma,
            "mode": mode,
        }
        print(
            f"  {label:34s} | tau={tau:.3f} gamma={gamma:.3f} mode={mode:15s} | "
            f"Test Acc={te_acc:.2f}% ({te_acc - full_d12_acc_te:+.2f}%) | "
            f"FLOPs Saved={te_saved:.2f}% | Avg Blocks={te_avg_blocks:.2f} | Hit={te_hit_rate:.1f}%"
        )

    calibrators_export = []
    for j in range(k - 1):
        calibrators_export.append({
            "depth": DEPTHS[j],
            "mean": cal.scalers[j].mean_.astype(np.float32),
            "scale": cal.scalers[j].scale_.astype(np.float32),
            "coef": cal.models[j].coef_.astype(np.float32),
            "intercept": cal.models[j].intercept_.astype(np.float32),
        })

    bundle = {
        "surv_net_state_dict": {key: val.cpu() for key, val in est.model.net.state_dict().items()},
        "scaler_mean": est.scaler.mean_.astype(np.float32),
        "scaler_scale": est.scaler.scale_.astype(np.float32),
        "calibrators": calibrators_export,
        "tuned_configs": tuned_configs,
        "depths": DEPTHS,
        "flops_map": flops_map,
        "router_mflops": router_mflops,
        "head_mflops": head_mflops,
        "class_names": {i: name for i, name in enumerate(CIFAR100_FINE_LABELS)},
        "test_metrics": test_metrics,
        "full_d12_test_acc_pct": round(full_d12_acc_te, 2),
    }

    torch.save(bundle, out_path)
    print(f"Saved CIFAR-100 router bundle to: {out_path}")
    return out_path


if __name__ == "__main__":
    build_bundle()
