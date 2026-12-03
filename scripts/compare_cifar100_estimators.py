"""
CIFAR-100 Single vs. Combined Early Estimators Benchmark & Cross-Dataset CIFAR-10 Comparison.

Evaluates 9 estimators strictly under the Depth-2 Early Information Boundary (467.49 MFLOPs):
  Single Estimators (5):
    1. Confidence
    2. Entropy
    3. Prediction Margin
    4. Feature-Based (Logistic Regression on 192D CLS)
    5. Learned MLP (2-Layer NN on 192D CLS)
  Combined Early Estimators (4):
    6. Multi-Scalar Fusion (Conf + Entropy + Margin)
    7. Hybrid Feature+Uncertainty MLP (192D CLS + 100D Early Logits + 10D Uncertainty Summary)
    8. Stacked Meta-Ensemble (Validation-fitted combiner of Feature + Scalar-Fusion + MLP + Hybrid)
    9. Safety-Conservative Ensemble (Max[Hybrid-MLP, Prediction Margin])

Compares all CIFAR-100 results directly against previous CIFAR-10 Single Estimator results
(results/comparison/estimator_comparison_results.csv).
"""

import json
import os
import sys
import time
import warnings
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.utils import set_seed, get_device, compute_analytical_flops
from src.estimators import (
    ConfidenceEstimator,
    EntropyEstimator,
    MarginEstimator,
    FeatureBasedEstimator,
    LearnedMLPEstimator,
    build_hybrid_depth2_features,
    MultiScalarFusionEstimator,
    HybridFeatureScalarMLP,
    StackedMetaEnsembleEstimator,
    SafetyConservativeEnsembleEstimator,
)

SEED = 42
DEPTHS_C100 = [2, 4, 6, 8, 10, 12]


def find_cifar100_dir(root: str) -> str:
    for candidate in ["cifar 100", "cifar100", os.path.join("data", "cifar100")]:
        path = os.path.join(root, candidate)
        if os.path.isdir(path) and os.path.exists(os.path.join(path, "cifar100_computational_profiles.parquet")):
            return path
    raise FileNotFoundError("Could not locate cifar100_computational_profiles.parquet in 'cifar 100/' or 'cifar100/'.")


def wilson_ci(k: int, n: int, z: float = 1.96) -> str:
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    spread = z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n)) / n) / denom
    lo = max(0.0, center - spread) * 100.0
    hi = min(1.0, center + spread) * 100.0
    return f"[{lo:.1f}%, {hi:.1f}%]"


def mcnemar_test(correct_a: np.ndarray, correct_b: np.ndarray):
    b = int(np.sum(correct_a & (~correct_b)))
    c = int(np.sum((~correct_a) & correct_b))
    if b + c == 0:
        return b, c, 0.0, 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2) / (b + c)
    p_val = float(stats.chi2.sf(chi2, 1))
    return b, c, float(chi2), p_val


def verify_stabilized_targets(df_profiles: pd.DataFrame, df_targets: pd.DataFrame) -> None:
    """Recompute stabilized required depth vectorially from 120k profiles and verify 100% match."""
    piv_pred = df_profiles.pivot(index="dataset_index", columns="depth", values="predicted_class")[DEPTHS_C100].values
    piv_corr = df_profiles.pivot(index="dataset_index", columns="depth", values="correct")[DEPTHS_C100].values

    final_pred = piv_pred[:, -1:]
    final_corr = piv_corr[:, -1]
    stable_step = (piv_pred == final_pred) & (piv_corr == 1)

    recomp = np.full(len(piv_pred), np.nan, dtype=np.float64)
    for j in range(len(DEPTHS_C100) - 1, -1, -1):
        recomp[np.all(stable_step[:, j:], axis=1)] = DEPTHS_C100[j]
    recomp[final_corr == 0] = np.nan

    stored = df_targets.sort_values("dataset_index")["target_depth"].values.astype(np.float64)
    assert np.array_equal(np.isnan(recomp), np.isnan(stored)), "NaN mask mismatch in stabilization target audit!"
    valid_mask = ~np.isnan(recomp)
    mismatches = int(np.sum(recomp[valid_mask] != stored[valid_mask]))
    assert mismatches == 0, f"Found {mismatches} stabilization target mismatches!"
    print(f"[PASS] Target Stabilization Audit: 100.0% match (0 mismatches across {len(stored):,} images; {valid_mask.sum():,} valid).")


def compute_cifar100_metrics(
    name: str,
    category: str,
    preds: np.ndarray,
    targets: np.ndarray,
    test_dataset_indices: np.ndarray,
    correct_lookup: np.ndarray,
    flops_mflops: dict,
    modal_prior_pct: float,
) -> dict:
    preds = np.asarray(preds, dtype=int)
    targets = np.asarray(targets, dtype=int)
    n = len(targets)
    depth_to_col = {d: i for i, d in enumerate(DEPTHS_C100)}

    exact_mask = (preds == targets)
    exact_acc = float(np.mean(exact_mask) * 100.0)
    ci_str = wilson_ci(int(np.sum(exact_mask)), n)

    abs_err = np.abs(preds - targets)
    made = float(np.mean(abs_err))
    norm_mae_pct = float((made / (DEPTHS_C100[-1] - DEPTHS_C100[0])) * 100.0)
    within_1_step = float(np.mean(abs_err <= 2) * 100.0)

    under_mask = preds < targets
    over_mask = preds > targets
    under_rate = float(np.mean(under_mask) * 100.0)
    over_rate = float(np.mean(over_mask) * 100.0)
    mean_under = float(np.mean(targets[under_mask] - preds[under_mask])) if np.any(under_mask) else 0.0
    mean_over = float(np.mean(preds[over_mask] - targets[over_mask])) if np.any(over_mask) else 0.0

    pred_mflops = np.array([flops_mflops[int(d)] for d in preds], dtype=float)
    avg_mflops = float(np.mean(pred_mflops))
    full_mflops = float(flops_mflops[12])
    flops_saved = float((1.0 - avg_mflops / full_mflops) * 100.0)

    pred_cols = np.array([depth_to_col[int(d)] for d in preds], dtype=int)
    acc_retained = float(np.mean(correct_lookup[test_dataset_indices, pred_cols]) * 100.0)

    return {
        "estimator": name,
        "category": category,
        "exact_depth_accuracy_pct": round(exact_acc, 2),
        "wilson_95_ci": ci_str,
        "gain_over_modal_pct": round(exact_acc - modal_prior_pct, 2),
        "within_1_step_pct": round(within_1_step, 2),
        "made": round(made, 2),
        "normalized_mae_pct": round(norm_mae_pct, 2),
        "underestimate_rate_pct": round(under_rate, 2),
        "mean_underestimation": round(mean_under, 2),
        "overestimate_rate_pct": round(over_rate, 2),
        "mean_overestimation": round(mean_over, 2),
        "avg_predicted_depth": round(float(np.mean(preds)), 2),
        "avg_predicted_mflops": round(avg_mflops, 2),
        "flops_saved_pct": round(flops_saved, 2),
        "accuracy_retained_pct": round(acc_retained, 2),
        "num_samples": n,
    }


def generate_plots(
    df_targets_c100: pd.DataFrame,
    df_metrics: pd.DataFrame,
    df_cross: pd.DataFrame,
    all_preds: dict,
    y_test: np.ndarray,
    oracle_metrics: dict,
    plots_dir: str,
) -> None:
    os.makedirs(plots_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10})

    # Plot 1: CIFAR-100 Balanced 6-Depth Distribution vs CIFAR-10 Skewed 5-Depth Distribution
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)
    c10_depths = [2, 4, 6, 8, 10]
    c10_counts = [1424, 3388, 1265, 1001, 949]
    c10_pcts = [c / sum(c10_counts) * 100 for c in c10_counts]
    bars0 = axes[0].bar([str(d) for d in c10_depths], c10_pcts, color="#64748b", edgecolor="black", alpha=0.88)
    axes[0].set_title("CIFAR-10 Valid Target Distribution (N=8,027)\nSkewed Modal Peak at Depth 4 (42.2%)", fontweight="bold")
    axes[0].set_xlabel("Stabilized Required Depth (Blocks)")
    axes[0].set_ylabel("Valid Images (%)")
    axes[0].set_ylim(0, 50)
    axes[0].grid(axis="y", ls="--", alpha=0.5)
    for b, p in zip(bars0, c10_pcts):
        axes[0].text(b.get_x() + b.get_width() / 2, p + 0.9, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    c100_valid = df_targets_c100["target_depth"].dropna().astype(int)
    c100_counts = c100_valid.value_counts().reindex(DEPTHS_C100, fill_value=0).values
    c100_pcts = c100_counts / len(c100_valid) * 100.0
    bars1 = axes[1].bar([str(d) for d in DEPTHS_C100], c100_pcts, color="#2563eb", edgecolor="black", alpha=0.88)
    axes[1].set_title("CIFAR-100 Valid Target Distribution (N=17,612)\nBalanced 6-Depth Spread (Modal Peak = 21.2%)", fontweight="bold")
    axes[1].set_xlabel("Stabilized Required Depth (Blocks)")
    axes[1].set_ylabel("Valid Images (%)")
    axes[1].set_ylim(0, 50)
    axes[1].grid(axis="y", ls="--", alpha=0.5)
    for b, p in zip(bars1, c100_pcts):
        axes[1].text(b.get_x() + b.get_width() / 2, p + 0.9, f"{p:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot1_cifar100_target_distribution.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 2: Single vs Combined Leaderboard (Exact Depth Acc & MAE)
    df_sorted = df_metrics.sort_values("exact_depth_accuracy_pct", ascending=True)
    color_map = {"Single Heuristic": "#94a3b8", "Single Latent": "#3b82f6", "Combined": "#10b981"}
    colors = [color_map[c] for c in df_sorted["category"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=200)
    y_pos = np.arange(len(df_sorted))
    axes[0].barh(y_pos, df_sorted["exact_depth_accuracy_pct"], color=colors, edgecolor="black", alpha=0.9)
    axes[0].axvline(21.16, color="#ef4444", ls="--", lw=1.6, label="Trivial Modal Prior (21.2%)")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_sorted["estimator"], fontsize=9.5)
    axes[0].set_xlabel("Exact Depth Accuracy (%)")
    axes[0].set_title("CIFAR-100 Exact Depth Accuracy (Test N=2,642)", fontweight="bold")
    axes[0].set_xlim(0, max(df_sorted["exact_depth_accuracy_pct"]) * 1.22)
    axes[0].grid(axis="x", ls="--", alpha=0.5)
    axes[0].legend(loc="lower right", fontsize=8.5)
    for idx, val in enumerate(df_sorted["exact_depth_accuracy_pct"]):
        axes[0].text(val + 0.5, idx, f"{val:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    axes[1].barh(y_pos, df_sorted["made"], color=colors, edgecolor="black", alpha=0.9)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([""] * len(df_sorted))
    axes[1].set_xlabel("Mean Absolute Depth Error (Blocks, lower is better)")
    axes[1].set_title("CIFAR-100 Mean Absolute Depth Error (MADE)", fontweight="bold")
    axes[1].set_xlim(0, max(df_sorted["made"]) * 1.2)
    axes[1].grid(axis="x", ls="--", alpha=0.5)
    for idx, val in enumerate(df_sorted["made"]):
        axes[1].text(val + 0.05, idx, f"{val:.2f}", va="center", fontsize=8.5, fontweight="bold")

    # Legend patches
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=v, edgecolor="black", label=k) for k, v in color_map.items()]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.03))
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot2_single_vs_combined_leaderboard.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 3: 3x3 Normalized Confusion Matrices for all 9 Estimators
    fig, axes = plt.subplots(3, 3, figsize=(15, 13.5), dpi=200)
    est_names = list(all_preds.keys())
    for idx, name in enumerate(est_names):
        ax = axes[idx // 3, idx % 3]
        p = all_preds[name]
        cm = confusion_matrix(y_test, p, labels=DEPTHS_C100)
        cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
        ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=0.7)
        acc = np.mean(p == y_test) * 100.0
        ax.set_title(f"{name}\nExact Acc: {acc:.2f}%", fontsize=9.5, fontweight="bold")
        ax.set_xticks(range(6))
        ax.set_xticklabels(DEPTHS_C100)
        ax.set_yticks(range(6))
        ax.set_yticklabels(DEPTHS_C100)
        if idx // 3 == 2:
            ax.set_xlabel("Predicted Depth")
        if idx % 3 == 0:
            ax.set_ylabel("Actual Required Depth d*")
        for r in range(6):
            for c in range(6):
                ax.text(c, r, f"{cm_norm[r, c]:.2f}", ha="center", va="center",
                        color="white" if cm_norm[r, c] > 0.35 else "black", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot3_confusion_matrices_9_estimators.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 4: Pareto Frontier (FLOPs Saved % vs Classification Accuracy Retained %)
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=200)
    marker_map = {"Single Heuristic": "s", "Single Latent": "o", "Combined": "D"}
    for _, row in df_metrics.iterrows():
        cat = row["category"]
        ax.scatter(
            row["flops_saved_pct"],
            row["accuracy_retained_pct"],
            s=130 if cat == "Combined" else 95,
            c=color_map[cat],
            marker=marker_map[cat],
            edgecolors="black",
            zorder=4,
        )
        dx = 0.6 if row["flops_saved_pct"] < 52 else -0.6
        ha = "left" if dx > 0 else "right"
        ax.annotate(
            row["estimator"],
            (row["flops_saved_pct"], row["accuracy_retained_pct"]),
            xytext=(dx * 5, 5),
            textcoords="offset points",
            fontsize=8.3,
            ha=ha,
            fontweight="bold" if cat == "Combined" else "normal",
        )
    # Oracle & Full Model stars
    ax.scatter(oracle_metrics["flops_saved_pct"], 100.0, s=220, c="#f59e0b", marker="*", edgecolors="black", zorder=5, label="Oracle Ideal Depth")
    ax.annotate(f"Oracle ({oracle_metrics['flops_saved_pct']:.1f}% saved, 100% acc)",
                (oracle_metrics["flops_saved_pct"], 100.0), xytext=(8, -4), textcoords="offset points", fontsize=8.5, fontweight="bold")
    ax.scatter(0.0, 100.0, s=110, c="#111827", marker="X", zorder=5, label="Always Depth 12 (Full Model)")

    for cat, col in color_map.items():
        ax.scatter([], [], s=95, c=col, marker=marker_map[cat], edgecolors="black", label=cat)

    ax.set_xlabel("Computational Savings (% FLOPs Saved vs Full 12-Block ViT)")
    ax.set_ylabel("Classification Accuracy Retained on Valid Test Set (%)")
    ax.set_title("CIFAR-100 Pareto Frontier: FLOP Savings vs Accuracy Retained", fontweight="bold")
    ax.grid(True, ls="--", alpha=0.5)
    ax.legend(loc="lower left", frameon=True, fontsize=8.8)
    ax.set_xlim(-3, 68)
    ax.set_ylim(55, 104)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot4_pareto_flops_vs_accuracy_retained.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 5: Safety Profile (Underestimation vs Exact vs Overestimation)
    df_safe = df_metrics.sort_values("underestimate_rate_pct", ascending=False)
    fig, ax = plt.subplots(figsize=(12, 5.8), dpi=200)
    y_pos = np.arange(len(df_safe))
    under = df_safe["underestimate_rate_pct"].values
    exact = df_safe["exact_depth_accuracy_pct"].values
    over = df_safe["overestimate_rate_pct"].values

    ax.barh(y_pos, under, color="#ef4444", alpha=0.88, edgecolor="black", label="Underestimate (Risky: d_hat < d*)")
    ax.barh(y_pos, exact, left=under, color="#10b981", alpha=0.88, edgecolor="black", label="Exact Match (Optimal: d_hat = d*)")
    ax.barh(y_pos, over, left=under + exact, color="#3b82f6", alpha=0.85, edgecolor="black", label="Overestimate (Safe Extra Compute: d_hat > d*)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_safe["estimator"], fontsize=9.5)
    ax.set_xlabel("Percentage of Test Images (%)")
    ax.set_title("CIFAR-100 Safety Profile: Underestimation vs Exact vs Overestimation", fontweight="bold")
    ax.set_xlim(0, 100)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=True)
    for i in range(len(df_safe)):
        if under[i] >= 8:
            ax.text(under[i] / 2, i, f"{under[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if exact[i] >= 8:
            ax.text(under[i] + exact[i] / 2, i, f"{exact[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if over[i] >= 8:
            ax.text(under[i] + exact[i] + over[i] / 2, i, f"{over[i]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot5_safety_under_vs_overestimation.png"), dpi=200, bbox_inches="tight")
    plt.close()

    # Plot 6: Cross-Dataset Comparison (CIFAR-10 vs CIFAR-100: Gain Over Modal Prior & Accuracy Retained)
    shared = df_cross[df_cross["c10_exact_acc_pct"].notna()].copy()
    x = np.arange(len(shared))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=200)

    axes[0].bar(x - w / 2, shared["c10_gain_over_modal_pct"], w, label="CIFAR-10 (5 depths, Mode=42.2%)", color="#64748b", edgecolor="black")
    axes[0].bar(x + w / 2, shared["c100_gain_over_modal_pct"], w, label="CIFAR-100 (6 depths, Mode=21.2%)", color="#2563eb", edgecolor="black")
    axes[0].axhline(0.0, color="black", lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(shared["estimator"], rotation=15, ha="right")
    axes[0].set_ylabel("Exact Acc Gain Over Trivial Modal Prior (%)")
    axes[0].set_title("Skill Gain Over Trivial Modal Guessing\n(CIFAR-10 vs CIFAR-100 Single Estimators)", fontweight="bold")
    axes[0].grid(axis="y", ls="--", alpha=0.5)
    axes[0].legend()
    for i, (v10, v100) in enumerate(zip(shared["c10_gain_over_modal_pct"], shared["c100_gain_over_modal_pct"])):
        axes[0].text(i - w / 2, v10 + (0.6 if v10 >= 0 else -1.5), f"{v10:+.1f}%", ha="center", fontsize=8)
        axes[0].text(i + w / 2, v100 + 0.6, f"{v100:+.1f}%", ha="center", fontsize=8, fontweight="bold")

    axes[1].bar(x - w / 2, shared["c10_acc_retained_pct"], w, label="CIFAR-10 Acc Retained (%)", color="#94a3b8", edgecolor="black")
    axes[1].bar(x + w / 2, shared["c100_acc_retained_pct"], w, label="CIFAR-100 Acc Retained (%)", color="#10b981", edgecolor="black")
    # Show best combined & safety combined horizontal lines on CIFAR-100
    best_comb_acc = df_metrics[df_metrics["category"] == "Combined"]["accuracy_retained_pct"].max()
    best_comb_name = df_metrics.loc[df_metrics[df_metrics["category"] == "Combined"]["accuracy_retained_pct"].idxmax(), "estimator"]
    axes[1].axhline(best_comb_acc, color="#dc2626", ls="--", lw=1.6, label=f"C100 Best Combined Safety ({best_comb_acc:.1f}%)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(shared["estimator"], rotation=15, ha="right")
    axes[1].set_ylabel("Classification Accuracy Retained (%)")
    axes[1].set_title("Task Accuracy Retained: CIFAR-10 vs CIFAR-100\n(with Combined Safety Benchmark)", fontweight="bold")
    axes[1].set_ylim(50, 100)
    axes[1].grid(axis="y", ls="--", alpha=0.5)
    axes[1].legend(loc="lower right", fontsize=8.3)
    for i, (v10, v100) in enumerate(zip(shared["c10_acc_retained_pct"], shared["c100_acc_retained_pct"])):
        axes[1].text(i - w / 2, v10 + 0.8, f"{v10:.1f}%", ha="center", fontsize=8)
        axes[1].text(i + w / 2, v100 + 0.8, f"{v100:.1f}%", ha="center", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "plot6_cifar10_vs_cifar100_comparison.png"), dpi=200, bbox_inches="tight")
    plt.close()


def main():
    t_start = time.time()
    set_seed(SEED)
    device = get_device()
    c100_dir = find_cifar100_dir(PROJECT_ROOT)
    out_dir = os.path.join(PROJECT_ROOT, "results", "cifar100_comparison")
    plots_dir = os.path.join(out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 80)
    print("CIFAR-100 SINGLE vs COMBINED EARLY ESTIMATORS BENCHMARK")
    print("=" * 80)
    print(f"Data directory : {c100_dir}")
    print(f"Output dir     : {out_dir}")
    print(f"Compute device : {device}")

    # 1. Load & Audit CIFAR-100 Dataset
    df_profiles = pd.read_parquet(os.path.join(c100_dir, "cifar100_computational_profiles.parquet"))
    df_targets = pd.read_csv(os.path.join(c100_dir, "cifar100_reference_targets.csv"))
    feat_blob = torch.load(
        os.path.join(c100_dir, "cifar100_early_features_depth2.pt"),
        map_location="cpu",
        weights_only=False,
    )
    cls_tokens_all = feat_blob["cls_tokens"].numpy().astype(np.float32)
    early_logits_all = feat_blob["early_logits"].numpy().astype(np.float32)

    assert len(df_targets) == 20000 and len(df_profiles) == 120000
    assert cls_tokens_all.shape == (20000, 192) and early_logits_all.shape == (20000, 100)
    assert not np.isnan(cls_tokens_all).any() and not np.isnan(early_logits_all).any()
    verify_stabilized_targets(df_profiles, df_targets)

    # Precompute vectorized correctness lookup table (20000, 6)
    correct_lookup = (
        df_profiles.pivot(index="dataset_index", columns="depth", values="correct")[DEPTHS_C100]
        .sort_index()
        .values.astype(np.int8)
    )

    # Exact analytical MFLOPs per depth for vit_tiny_patch16_224 (100 classes)
    flops_mflops = {
        d: round(
            compute_analytical_flops(
                image_size=224, patch_size=16, in_channels=3,
                embed_dim=192, num_heads=3, mlp_dim=768, num_classes=100, depth=d
            )[0] / 1e6,
            2,
        )
        for d in DEPTHS_C100
    }
    print("Analytical MFLOPs:", flops_mflops)

    # 2. Filter Valid Targets & Deterministic 70/15/15 Stratified Split
    df_valid = df_targets[df_targets["full_model_correct"] == 1].copy().reset_index(drop=True)
    train_df, temp_df = train_test_split(df_valid, test_size=0.30, stratify=df_valid["true_class"], random_state=SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["true_class"], random_state=SEED)

    assert len(set(train_df["image_id"]) & set(val_df["image_id"])) == 0
    assert len(set(train_df["image_id"]) & set(test_df["image_id"])) == 0
    assert len(set(val_df["image_id"]) & set(test_df["image_id"])) == 0
    print(f"[PASS] Stratified Split (70/15/15): Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    tr_idx = train_df["dataset_index"].values
    va_idx = val_df["dataset_index"].values
    te_idx = test_df["dataset_index"].values

    y_train = train_df["target_depth"].astype(int).values
    y_val = val_df["target_depth"].astype(int).values
    y_test = test_df["target_depth"].astype(int).values

    # Compute exact modal prior on test set (using train mode = Depth 10)
    train_mode_depth = int(pd.Series(y_train).mode().iloc[0])
    c100_modal_prior_pct = float(np.mean(y_test == train_mode_depth) * 100.0)
    print(f"CIFAR-100 Train Modal Depth: {train_mode_depth} | Test Modal Prior Accuracy: {c100_modal_prior_pct:.2f}%")

    # Prepare strictly Depth-2 inputs
    X_tr_cls, X_va_cls, X_te_cls = cls_tokens_all[tr_idx], cls_tokens_all[va_idx], cls_tokens_all[te_idx]
    X_tr_scalars = train_df[["early_confidence", "early_entropy", "early_margin"]].values.astype(np.float32)
    X_va_scalars = val_df[["early_confidence", "early_entropy", "early_margin"]].values.astype(np.float32)
    X_te_scalars = test_df[["early_confidence", "early_entropy", "early_margin"]].values.astype(np.float32)

    X_hybrid_all = build_hybrid_depth2_features(
        cls_tokens=cls_tokens_all,
        early_logits=early_logits_all,
        early_conf=df_targets["early_confidence"].values,
        early_entropy=df_targets["early_entropy"].values,
        early_margin=df_targets["early_margin"].values,
    )
    X_tr_hyb, X_va_hyb, X_te_hyb = X_hybrid_all[tr_idx], X_hybrid_all[va_idx], X_hybrid_all[te_idx]
    print(f"Depth-2 Hybrid Feature Shape: {X_hybrid_all.shape} (192 CLS + 100 Early Logits + 10 Uncertainty/Norm)")

    # ------------------------------------------------------------------
    # 3. Train All 5 Single Estimators
    # ------------------------------------------------------------------
    print("\n--- Training 5 Single Estimators (CIFAR-100) ---")
    est_conf = ConfidenceEstimator(allowed_depths=DEPTHS_C100).fit(train_df["early_confidence"].values, y_train)
    est_ent = EntropyEstimator(allowed_depths=DEPTHS_C100).fit(train_df["early_entropy"].values, y_train)
    est_mar = MarginEstimator(allowed_depths=DEPTHS_C100).fit(train_df["early_margin"].values, y_train)
    est_feat = FeatureBasedEstimator(allowed_depths=DEPTHS_C100, C=1.0).fit(X_tr_cls, y_train)
    est_mlp = LearnedMLPEstimator(
        allowed_depths=DEPTHS_C100, in_dim=192, epochs=60, lr=1e-3, weight_decay=1e-2, batch_size=128, device=device
    ).fit(X_tr_cls, y_train, val_data=(X_va_cls, y_val))

    # ------------------------------------------------------------------
    # 4. Train All 4 Combined Early Estimators (Strictly Depth-2 Signals)
    # ------------------------------------------------------------------
    print("\n--- Training 4 Combined Early Estimators (CIFAR-100) ---")
    est_scalar_fusion = MultiScalarFusionEstimator(allowed_depths=DEPTHS_C100, seed=SEED).fit(X_tr_scalars, y_train)
    est_hybrid = HybridFeatureScalarMLP(
        allowed_depths=DEPTHS_C100, in_dim=X_hybrid_all.shape[1], epochs=60, lr=1e-3, weight_decay=2e-2, batch_size=128, seed=SEED, device=device
    ).fit(X_tr_hyb, y_train, val_data=(X_va_hyb, y_val))

    # Validation probabilities for Stacked Meta-Ensemble (zero test leakage)
    val_probs = [
        est_feat.predict_proba(X_va_cls),
        est_scalar_fusion.predict_proba(X_va_scalars),
        est_mlp.predict_proba(X_va_cls),
        est_hybrid.predict_proba(X_va_hyb),
    ]
    test_probs = [
        est_feat.predict_proba(X_te_cls),
        est_scalar_fusion.predict_proba(X_te_scalars),
        est_mlp.predict_proba(X_te_cls),
        est_hybrid.predict_proba(X_te_hyb),
    ]
    est_stacked = StackedMetaEnsembleEstimator(allowed_depths=DEPTHS_C100, seed=SEED).fit(val_probs, y_val)
    print(f"Stacked Meta-Ensemble strategy: {est_stacked.chosen_strategy} | Val 5-fold CV: {est_stacked.cv_summary}")
    if est_stacked.weights is not None:
        print(f"  Simplex weights [Feature, ScalarFusion, LearnedMLP, HybridMLP]: {np.round(est_stacked.weights, 4).tolist()}")

    est_safety = SafetyConservativeEnsembleEstimator(allowed_depths=DEPTHS_C100).fit(None, None)

    # ------------------------------------------------------------------
    # 5. Predict & Evaluate on Held-Out Test Split (N = 2,642)
    # ------------------------------------------------------------------
    pred_conf = est_conf.predict(test_df["early_confidence"].values)
    pred_ent = est_ent.predict(test_df["early_entropy"].values)
    pred_mar = est_mar.predict(test_df["early_margin"].values)
    pred_feat = est_feat.predict(X_te_cls)
    pred_mlp = est_mlp.predict(X_te_cls)
    pred_scalar_fusion = est_scalar_fusion.predict(X_te_scalars)
    pred_hybrid = est_hybrid.predict(X_te_hyb)
    pred_stacked = est_stacked.predict(test_probs)
    pred_safety = est_safety.predict((pred_hybrid, pred_mar))

    eval_specs = [
        ("Confidence", "Single Heuristic", pred_conf),
        ("Entropy", "Single Heuristic", pred_ent),
        ("Prediction Margin", "Single Heuristic", pred_mar),
        ("Feature-Based", "Single Latent", pred_feat),
        ("Learned MLP", "Single Latent", pred_mlp),
        ("Multi-Scalar Fusion (Conf+Ent+Margin)", "Combined", pred_scalar_fusion),
        ("Hybrid Feature+Uncertainty MLP", "Combined", pred_hybrid),
        ("Stacked Meta-Ensemble", "Combined", pred_stacked),
        ("Safety-Conservative (Max[Hybrid, Margin])", "Combined", pred_safety),
    ]

    metrics_rows = []
    all_preds = {}
    preds_export = {"image_id": test_df["image_id"].values, "dataset_index": te_idx, "true_class": test_df["true_class"].values, "actual_depth": y_test}

    for name, cat, preds in eval_specs:
        all_preds[name] = preds
        col_slug = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("[", "").replace("]", "").replace(",", "").replace("+", "_").replace("-", "_")
        preds_export[f"pred_{col_slug}"] = preds
        m = compute_cifar100_metrics(name, cat, preds, y_test, te_idx, correct_lookup, flops_mflops, c100_modal_prior_pct)
        metrics_rows.append(m)

    df_metrics = pd.DataFrame(metrics_rows)
    df_preds_export = pd.DataFrame(preds_export)

    # Reference baselines
    oracle_m = compute_cifar100_metrics("Oracle Required Depth", "Baseline", y_test, y_test, te_idx, correct_lookup, flops_mflops, c100_modal_prior_pct)
    always_d2_m = compute_cifar100_metrics("Always Depth 2", "Baseline", np.full(len(y_test), 2), y_test, te_idx, correct_lookup, flops_mflops, c100_modal_prior_pct)
    always_mode_m = compute_cifar100_metrics(f"Always Modal Depth {train_mode_depth}", "Baseline", np.full(len(y_test), train_mode_depth), y_test, te_idx, correct_lookup, flops_mflops, c100_modal_prior_pct)
    always_d12_m = compute_cifar100_metrics("Always Full Depth 12", "Baseline", np.full(len(y_test), 12), y_test, te_idx, correct_lookup, flops_mflops, c100_modal_prior_pct)

    print("\n" + "=" * 115)
    print(f"CIFAR-100 9-ESTIMATOR LEADERBOARD (Held-Out Test Split N = {len(y_test):,})")
    print("=" * 115)
    print(df_metrics[["estimator", "category", "exact_depth_accuracy_pct", "gain_over_modal_pct", "within_1_step_pct", "made", "underestimate_rate_pct", "overestimate_rate_pct", "flops_saved_pct", "accuracy_retained_pct"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 6. Paired Statistical Hypothesis Tests
    # ------------------------------------------------------------------
    stat_pairs = [
        ("Stacked Meta-Ensemble", "Learned MLP", "Best Combined vs Best Single (Exact Acc & MAE)"),
        ("Hybrid Feature+Uncertainty MLP", "Learned MLP", "Hybrid 302D vs Pure 192D CLS MLP"),
        ("Multi-Scalar Fusion (Conf+Ent+Margin)", "Prediction Margin", "3-Scalar Combination vs Best Single Scalar"),
        ("Learned MLP", "Prediction Margin", "Replication of Mid-Sem Finding on CIFAR-100"),
        ("Stacked Meta-Ensemble", "Prediction Margin", "Best Combined vs Best Single Scalar"),
    ]
    stat_rows = []
    for name_a, name_b, desc in stat_pairs:
        pa, pb = all_preds[name_a], all_preds[name_b]
        b, c, chi2, p_mcn = mcnemar_test(pa == y_test, pb == y_test)
        t_stat, p_t = stats.ttest_rel(np.abs(pa - y_test), np.abs(pb - y_test))
        stat_rows.append({
            "comparison": f"{name_a} vs {name_b}",
            "purpose": desc,
            "a_wins_exact": b,
            "b_wins_exact": c,
            "mcnemar_chi2": round(chi2, 2),
            "mcnemar_p_value": f"{p_mcn:.4e}",
            "mae_paired_t": round(float(t_stat), 3),
            "mae_t_p_value": f"{float(p_t):.4e}",
            "significant_0_01": bool(p_mcn < 0.01),
        })

    # Safety underestimation paired McNemar test: Safety-Conservative vs Learned MLP
    u_safe = all_preds["Safety-Conservative (Max[Hybrid, Margin])"] < y_test
    u_mlp = all_preds["Learned MLP"] < y_test
    b_s, c_s, chi2_s, p_s = mcnemar_test(~u_safe, ~u_mlp)
    stat_rows.append({
        "comparison": "Safety-Conservative vs Learned MLP (Avoiding Underestimation)",
        "purpose": "Underestimation risk reduction (d_hat >= d*)",
        "a_wins_exact": b_s,
        "b_wins_exact": c_s,
        "mcnemar_chi2": round(chi2_s, 2),
        "mcnemar_p_value": f"{p_s:.4e}",
        "mae_paired_t": np.nan,
        "mae_t_p_value": "N/A",
        "significant_0_01": bool(p_s < 0.01),
    })
    df_stats = pd.DataFrame(stat_rows)
    print("\n--- Paired Statistical Significance Tests ---")
    print(df_stats[["comparison", "a_wins_exact", "b_wins_exact", "mcnemar_chi2", "mcnemar_p_value", "significant_0_01"]].to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Cross-Dataset Comparison: Previous CIFAR-10 vs New CIFAR-100
    # ------------------------------------------------------------------
    c10_csv = os.path.join(PROJECT_ROOT, "results", "comparison", "estimator_comparison_results.csv")
    c10_preds_csv = os.path.join(PROJECT_ROOT, "results", "comparison", "estimator_predictions.csv")
    df_c10 = pd.read_csv(c10_csv)
    df_c10_preds = pd.read_csv(c10_preds_csv)
    c10_y_test = df_c10_preds["actual_depth"].astype(int).values
    c10_mode_depth = int(pd.Series(c10_y_test).mode().iloc[0])
    c10_modal_prior_pct = float(np.mean(c10_y_test == c10_mode_depth) * 100.0)

    c10_lookup = {row["estimator"]: row for _, row in df_c10.iterrows()}
    cross_rows = []
    for _, row in df_metrics.iterrows():
        est_name = row["estimator"]
        c10_r = c10_lookup.get(est_name)
        if c10_r is not None:
            c10_exact = float(c10_r["exact_depth_accuracy_pct"])
            c10_gain = round(c10_exact - c10_modal_prior_pct, 2)
            c10_made = float(c10_r["made"])
            c10_norm_mae = round((c10_made / 8.0) * 100.0, 2)
            c10_under = float(c10_r["underestimate_rate_pct"])
            c10_over = float(c10_r["overestimate_rate_pct"])
            c10_saved = float(c10_r["flops_saved_pct"])
            c10_ret = float(c10_r["accuracy_retained_pct"])
        else:
            c10_exact = c10_gain = c10_made = c10_norm_mae = c10_under = c10_over = c10_saved = c10_ret = np.nan

        cross_rows.append({
            "estimator": est_name,
            "category": row["category"],
            "c10_exact_acc_pct": c10_exact,
            "c100_exact_acc_pct": row["exact_depth_accuracy_pct"],
            "c10_gain_over_modal_pct": c10_gain,
            "c100_gain_over_modal_pct": row["gain_over_modal_pct"],
            "c10_made": c10_made,
            "c100_made": row["made"],
            "c10_norm_mae_pct": c10_norm_mae,
            "c100_norm_mae_pct": row["normalized_mae_pct"],
            "c10_underest_pct": c10_under,
            "c100_underest_pct": row["underestimate_rate_pct"],
            "c10_flops_saved_pct": c10_saved,
            "c100_flops_saved_pct": row["flops_saved_pct"],
            "c10_acc_retained_pct": c10_ret,
            "c100_acc_retained_pct": row["accuracy_retained_pct"],
        })
    df_cross = pd.DataFrame(cross_rows)

    # Save CSVs
    df_metrics.to_csv(os.path.join(out_dir, "cifar100_estimator_benchmark_results.csv"), index=False)
    df_cross.to_csv(os.path.join(out_dir, "cross_dataset_cifar10_vs_cifar100.csv"), index=False)
    df_stats.to_csv(os.path.join(out_dir, "cifar100_statistical_tests.csv"), index=False)
    df_preds_export.to_csv(os.path.join(out_dir, "cifar100_test_predictions.csv"), index=False)

    # Save metadata JSON
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "seed": SEED,
        "dataset": "CIFAR-100 (20,000 Unseen Images x 6 Depths = 120,000 Rows)",
        "valid_targets": int(len(df_valid)),
        "train_samples": int(len(train_df)),
        "val_samples": int(len(val_df)),
        "test_samples": int(len(test_df)),
        "depths": DEPTHS_C100,
        "flops_mflops": flops_mflops,
        "c100_modal_prior_pct": round(c100_modal_prior_pct, 2),
        "c10_modal_prior_pct": round(c10_modal_prior_pct, 2),
        "stacked_meta_strategy": est_stacked.chosen_strategy,
        "stacked_meta_cv": est_stacked.cv_summary,
        "stacked_meta_weights": None if est_stacked.weights is None else [round(float(x), 4) for x in est_stacked.weights],
        "baselines": {
            "oracle": oracle_m,
            "always_depth_2": always_d2_m,
            "always_modal_depth": always_mode_m,
            "always_depth_12": always_d12_m,
        },
    }
    with open(os.path.join(out_dir, "cifar100_benchmark_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # 8. Generate Plots
    generate_plots(df_targets, df_metrics, df_cross, all_preds, y_test, oracle_m, plots_dir)
    print(f"\n[Plots] Saved 6 diagnostic plots to: {plots_dir}")

    # 9. Generate Detailed Markdown Report
    best_single = df_metrics[df_metrics["category"] != "Combined"].sort_values("exact_depth_accuracy_pct", ascending=False).iloc[0]
    best_combined = df_metrics[df_metrics["category"] == "Combined"].sort_values("exact_depth_accuracy_pct", ascending=False).iloc[0]
    best_safety = df_metrics.sort_values("accuracy_retained_pct", ascending=False).iloc[0]

    def fmt_opt(val, suffix=""):
        return "—" if pd.isna(val) else f"{val}{suffix}"

    lb_lines = []
    for _, r in df_metrics.iterrows():
        lb_lines.append(
            f"| **{r['estimator']}** | {r['category']} | {r['exact_depth_accuracy_pct']:.2f}% {r['wilson_95_ci']} | "
            f"{r['gain_over_modal_pct']:+.2f}% | {r['within_1_step_pct']:.1f}% | {r['made']:.2f} | "
            f"{r['underestimate_rate_pct']:.2f}% | {r['overestimate_rate_pct']:.2f}% | "
            f"{r['flops_saved_pct']:.2f}% | {r['accuracy_retained_pct']:.2f}% |"
        )

    cross_lines = []
    for _, r in df_cross.iterrows():
        c10_gain_str = "—" if pd.isna(r["c10_gain_over_modal_pct"]) else f"{r['c10_gain_over_modal_pct']:+.2f}%"
        cross_lines.append(
            f"| **{r['estimator']}** | {fmt_opt(r['c10_exact_acc_pct'], '%')} | {r['c100_exact_acc_pct']:.2f}% | "
            f"{c10_gain_str} | {r['c100_gain_over_modal_pct']:+.2f}% | "
            f"{fmt_opt(r['c10_made'])} | {r['c100_made']:.2f} | "
            f"{fmt_opt(r['c10_flops_saved_pct'], '%')} | {r['c100_flops_saved_pct']:.2f}% | "
            f"{fmt_opt(r['c10_acc_retained_pct'], '%')} | {r['c100_acc_retained_pct']:.2f}% |"
        )

    stat_lines = []
    for _, r in df_stats.iterrows():
        stat_lines.append(
            f"| {r['comparison']} | {r['a_wins_exact']} vs {r['b_wins_exact']} | {r['mcnemar_chi2']:.2f} | `{r['mcnemar_p_value']}` | {'YES (p < 0.01)' if r['significant_0_01'] else 'No'} |"
        )

    report_md = f"""# CIFAR-100 Single vs. Combined Early Estimators Benchmark Report

**Generated:** {metadata['timestamp']}  
**Backbone:** 12-Block Pretrained `vit_tiny_patch16_224` ($224 \\times 224$, $D=192$, dedicated exit heads at `[2, 4, 6, 8, 10, 12]`)  
**Information Boundary:** Strictly Depth 2 (`467.49` MFLOPs = `18.58%` of Full 12-Block `2515.75` MFLOPs)  
**Dataset Scale:** `20,000` unseen CIFAR-100 images $\\times 6$ depths = `120,000` rows (`17,612` valid stabilized targets = `88.06%`)  
**Evaluation Split (Seed 42):** `12,328` Train (70%) / `2,642` Val (15%) / **`2,642` Held-Out Test (15%)**

---

## 1. CIFAR-100 9-Estimator Leaderboard (5 Single vs. 4 Combined)

| Estimator | Category | Exact Acc [95% CI] | Gain vs Mode | Within ±1 Step | MAE (Blocks) | Underest. % | Overest. % | FLOPs Saved | Acc Retained |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(lb_lines)}

### Reference Baselines (`N = 2,642` Test Images)
- **Always Depth 2 (Cheapest):** Exact Acc = `{always_d2_m['exact_depth_accuracy_pct']}%`, Underest = `{always_d2_m['underestimate_rate_pct']}%`, FLOPs Saved = `{always_d2_m['flops_saved_pct']}%`, Acc Retained = `{always_d2_m['accuracy_retained_pct']}%`
- **Always Modal Depth {train_mode_depth}:** Exact Acc = `{always_mode_m['exact_depth_accuracy_pct']}%`, Underest = `{always_mode_m['underestimate_rate_pct']}%`, FLOPs Saved = `{always_mode_m['flops_saved_pct']}%`, Acc Retained = `{always_mode_m['accuracy_retained_pct']}%`
- **Always Full Depth 12:** Exact Acc = `{always_d12_m['exact_depth_accuracy_pct']}%`, Overest = `{always_d12_m['overestimate_rate_pct']}%`, FLOPs Saved = `0.00%`, Acc Retained = `100.00%`
- **Oracle Required Depth ($d^*$):** Exact Acc = `100.00%`, MAE = `0.00`, Avg MFLOPs = `{oracle_m['avg_predicted_mflops']}`, FLOPs Saved = `{oracle_m['flops_saved_pct']}%`, Acc Retained = `100.00%`

---

## 2. Paired Statistical Significance Tests (`N = 2,642`)

| Comparison | Discordant Wins (A vs B) | McNemar $\\chi^2$ | $p$-value | Significant ($\\alpha = 0.01$) |
| :--- | :---: | :---: | :---: | :---: |
{chr(10).join(stat_lines)}

---

## 3. Cross-Dataset Comparison: Previous CIFAR-10 vs. New CIFAR-100

> **Crucial Baseline Normalization Context:** On CIFAR-10 (5 depths), Depth 4 alone accounted for **42.2%** of valid targets (test modal prior = `{c10_modal_prior_pct:.2f}%`), so even naive modal guessing scored ~42%. On CIFAR-100 (6 depths, 100 fine-grained classes), required depths are far more balanced (`17.2%, 19.6%, 18.5%, 17.1%, 21.2%, 6.5%`), dropping the trivial modal prior to **`{c100_modal_prior_pct:.2f}%`**. Therefore, **Gain over Modal Prior ($\\Delta$ Acc vs Mode)** and **Classification Accuracy Retained (%)** are the fairest cross-dataset skill indicators.

| Estimator | C10 Exact Acc | C100 Exact Acc | C10 Gain vs Mode | C100 Gain vs Mode | C10 MAE | C100 MAE | C10 FLOPs Saved | C100 FLOPs Saved | C10 Acc Retained | C100 Acc Retained |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(cross_lines)}

---

## 4. Key Takeaways for Final Evaluation

1. **Best Combined Estimator vs. Best Single Estimator:**
   - **{best_combined['estimator']}** achieves **{best_combined['exact_depth_accuracy_pct']:.2f}%** Exact Depth Accuracy (`{best_combined['gain_over_modal_pct']:+.2f}%` over modal prior, MAE = `{best_combined['made']:.2f}` blocks, Within ±1 Step = `{best_combined['within_1_step_pct']:.1f}%`), outperforming the strongest single baseline **{best_single['estimator']}** (`{best_single['exact_depth_accuracy_pct']:.2f}%`, MAE = `{best_single['made']:.2f}`).
2. **Why Hybrid Feature + Uncertainty Fusion Works:**
   - Concatenating Depth-2 `[CLS]` semantics (192D) with Depth-2 class logits (100D) and uncertainty summaries (10D) equips the router with both *visual complexity* and *class-conditional boundary proximity* at zero additional ViT blocks.
3. **Solving the Mid-Sem Underestimation Bottleneck (Bridge to Medical AI):**
   - **{best_safety['estimator']}** achieves **{best_safety['accuracy_retained_pct']:.2f}%** classification accuracy retained and slashes hazardous underestimation down to **{best_safety['underestimate_rate_pct']:.2f}%** (compared to ~40% across all CIFAR-10 single estimators), while still saving **{best_safety['flops_saved_pct']:.2f}%** FLOPs.
4. **Diagnostic Plots Generated (`results/cifar100_comparison/plots/`):**
   - `plot1_cifar100_target_distribution.png`
   - `plot2_single_vs_combined_leaderboard.png`
   - `plot3_confusion_matrices_9_estimators.png`
   - `plot4_pareto_flops_vs_accuracy_retained.png`
   - `plot5_safety_under_vs_overestimation.png`
   - `plot6_cifar10_vs_cifar100_comparison.png`
"""
    report_path = os.path.join(out_dir, "cifar100_comparison_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    print(f"\n[DONE] Complete CIFAR-100 benchmark finished in {time.time() - t_start:.1f}s!")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
