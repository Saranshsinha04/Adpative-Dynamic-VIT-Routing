"""
Profile generator for the CIFAR-10 reference dataset.
Performs efficient batched intermediate depth sweeps, gathers detailed metrics,
saves raw logits, generates plots, and outputs human-readable summary reports.
"""

import os
import time
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    from src.model import ReferenceViT
    from src.dataset import CIFAR10_CLASSES
    from src.metrics import evaluate_batch_metrics
    from src.utils import get_device, save_json, compute_analytical_flops
except ImportError:
    from .model import ReferenceViT
    from .dataset import CIFAR10_CLASSES
    from .metrics import evaluate_batch_metrics
    from .utils import get_device, save_json, compute_analytical_flops



class ProfileGenerator:
    """
    Generates reference computational profiles for a set of CIFAR-10 images
    evaluated across multiple Transformer depths.
    """

    def __init__(
        self,
        model: ReferenceViT,
        depths: Optional[List[int]] = None,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.depths = sorted(depths if depths is not None else [2, 4, 6, 8, 10])
        self.device = device if device is not None else get_device()
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate_profiles(
        self,
        dataloader: DataLoader,
        output_dir: str = "data/profiles",
        results_dir: str = "results",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> pd.DataFrame:
        """
        Run depth sweep across dataloader and collect all metrics and raw logits.

        Args:
            dataloader: Deterministic evaluation DataLoader.
            output_dir: Output directory for dataset parquet/csv.
            results_dir: Directory for summaries, plots, and raw logits.
            metadata: Experiment metadata dictionary to record.

        Returns:
            Long-format pandas DataFrame containing the profiles.
        """
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)
        plots_dir = os.path.join(results_dir, "plots")
        raw_logits_dir = os.path.join(results_dir, "raw_logits")
        os.makedirs(plots_dir, exist_ok=True)
        os.makedirs(raw_logits_dir, exist_ok=True)

        rows: List[Dict[str, Any]] = []
        raw_logits_store: Dict[str, Dict[int, List[float]]] = {}

        global_sample_idx = 0

        # Precompute FLOPs for all evaluated depths
        flops_by_depth = {
            d: self.model.get_flops_for_depth(d) for d in self.depths
        }

        print(f"[Profiles] Starting depth sweep over {len(dataloader.dataset)} images across depths: {self.depths}")

        for images, targets, dataset_indices in tqdm(dataloader, desc="Profiling Depths"):
            B = images.shape[0]
            images = images.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            # Timing measurement (with GPU synchronization if available)
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            t_start = time.perf_counter()

            # Execute single forward pass collecting intermediate representations
            depth_logits_dict = self.model.forward_intermediate_depths(images, self.depths)

            if self.device.type == "cuda":
                torch.cuda.synchronize()
            total_elapsed_ms = (time.perf_counter() - t_start) * 1000.0
            time_per_sample_ms = total_elapsed_ms / B

            # Canonical final prediction is depth 10
            max_depth = max(self.depths)
            final_logits = depth_logits_dict[max_depth]
            final_predictions = final_logits.argmax(dim=-1)

            # Evaluate metrics for each depth
            for depth in self.depths:
                logits = depth_logits_dict[depth]
                metrics = evaluate_batch_metrics(logits, targets, final_predictions)

                # Move metrics to CPU for table insertion
                preds_cpu = metrics["predicted_class"].cpu().numpy()
                top1_cpu = metrics["top1_confidence"].cpu().numpy()
                top2_cpu = metrics["top2_confidence"].cpu().numpy()
                margin_cpu = metrics["prediction_margin"].cpu().numpy()
                entropy_cpu = metrics["entropy"].cpu().numpy()
                correct_cpu = metrics["correct"].cpu().numpy()
                agree_cpu = metrics["agrees_with_final"].cpu().numpy()
                logits_cpu = logits.cpu().numpy()

                for b in range(B):
                    image_id = f"img_{global_sample_idx + b:03d}"
                    ds_idx = int(dataset_indices[b])
                    tgt = int(targets[b])
                    pred = int(preds_cpu[b])

                    row = {
                        "image_id": image_id,
                        "dataset_index": ds_idx,
                        "true_class": tgt,
                        "true_class_name": CIFAR10_CLASSES[tgt],
                        "depth": depth,
                        "predicted_class": pred,
                        "predicted_class_name": CIFAR10_CLASSES[pred],
                        "top1_confidence": float(top1_cpu[b]),
                        "top2_confidence": float(top2_cpu[b]),
                        "prediction_margin": float(margin_cpu[b]),
                        "entropy": float(entropy_cpu[b]),
                        "correct": int(correct_cpu[b]),
                        "agrees_with_final": int(agree_cpu[b]),
                        "estimated_flops": flops_by_depth[depth],
                        "cumulative_flops": flops_by_depth[depth],
                        "inference_time_ms": float(time_per_sample_ms),
                    }
                    rows.append(row)

                    # Store raw logits
                    if image_id not in raw_logits_store:
                        raw_logits_store[image_id] = {
                            "dataset_index": ds_idx,
                            "true_class": tgt,
                            "logits_by_depth": {},
                        }
                    raw_logits_store[image_id]["logits_by_depth"][depth] = logits_cpu[b].tolist()

            global_sample_idx += B

        # 1. Build and save main computational profiles DataFrame
        df_profiles = pd.DataFrame(rows)

        # Sort cleanly by image_id, depth
        df_profiles.sort_values(by=["image_id", "depth"], inplace=True)
        df_profiles.reset_index(drop=True, inplace=True)

        csv_path = os.path.join(output_dir, "computational_profiles.csv")
        parquet_path = os.path.join(output_dir, "computational_profiles.parquet")
        df_profiles.to_csv(csv_path, index=False)
        try:
            df_profiles.to_parquet(parquet_path, index=False)
            print(f"[Profiles] Saved parquet dataset to: {parquet_path}")
        except Exception as e:
            print(f"[Profiles] Warning: parquet export failed ({e}), CSV is preserved at {csv_path}")

        print(f"[Profiles] Saved CSV dataset to: {csv_path} ({len(df_profiles)} rows)")

        # 2. Save raw logits
        logits_path = os.path.join(raw_logits_dir, "profile_logits.pt")
        torch.save(raw_logits_store, logits_path)
        print(f"[Profiles] Saved raw logits to: {logits_path}")

        # 3. Build image-level summary table (derived reference targets)
        summary_rows = []
        for img_id, group in df_profiles.groupby("image_id"):
            group_sorted = group.sort_values(by="depth")
            true_class = group_sorted["true_class"].iloc[0]
            true_class_name = group_sorted["true_class_name"].iloc[0]
            ds_index = group_sorted["dataset_index"].iloc[0]

            final_row = group_sorted[group_sorted["depth"] == max_depth].iloc[0]
            final_pred = final_row["predicted_class"]
            final_pred_name = final_row["predicted_class_name"]
            final_correct = final_row["correct"]

            # Required depth for correctness: first depth where correct == 1
            correct_depths = group_sorted[group_sorted["correct"] == 1]["depth"]
            req_depth_correct = int(correct_depths.iloc[0]) if len(correct_depths) > 0 else None

            # Required depth for final agreement: first depth where agrees_with_final == 1
            # Note: an image might agree at depth 2, disagree at depth 4, agree at depth 10.
            # Stable agreement is minimum depth d such that it agrees from d to max_depth:
            agree_depths = group_sorted[group_sorted["agrees_with_final"] == 1]["depth"]
            req_depth_agree = int(agree_depths.iloc[0]) if len(agree_depths) > 0 else None

            summary_rows.append({
                "image_id": img_id,
                "dataset_index": ds_index,
                "true_class": true_class,
                "true_class_name": true_class_name,
                "final_prediction": final_pred,
                "final_prediction_name": final_pred_name,
                "final_correct": final_correct,
                "reference_required_depth_correct": req_depth_correct,
                "reference_required_depth_final_agreement": req_depth_agree,
            })

        df_summary = pd.DataFrame(summary_rows)
        summary_csv = os.path.join(results_dir, "reference_profiles_summary.csv")
        df_summary.to_csv(summary_csv, index=False)
        print(f"[Profiles] Saved image-level summary to: {summary_csv}")

        # 4. Generate plots
        self.generate_diagnostic_plots(df_profiles, plots_dir)

        # 5. Generate human-readable summary report
        report_path = os.path.join(results_dir, "summary_report.md")
        self.generate_summary_report(df_profiles, df_summary, report_path)

        # 6. Save experiment metadata
        if metadata is not None:
            meta_path = os.path.join(results_dir, "experiment_metadata.json")
            save_json(metadata, meta_path)
            print(f"[Profiles] Saved experiment metadata to: {meta_path}")

        return df_profiles

    def generate_diagnostic_plots(self, df: pd.DataFrame, output_dir: str) -> None:
        """Generate and save the required diagnostic depth plots."""
        depth_stats = df.groupby("depth").agg({
            "correct": "mean",
            "top1_confidence": "mean",
            "entropy": "mean",
            "prediction_margin": "mean",
            "agrees_with_final": "mean",
            "estimated_flops": "first",
        }).reset_index()

        depths = depth_stats["depth"].values

        # Plot 1: Accuracy vs Depth
        plt.figure(figsize=(7, 4.5))
        plt.plot(depths, depth_stats["correct"] * 100, marker="o", color="#1f77b4", linewidth=2.5)
        plt.title("Reference Model Accuracy vs. Depth", fontsize=13, fontweight="bold")
        plt.xlabel("ViT Transformer Depth (Number of Blocks)", fontsize=11)
        plt.ylabel("Accuracy (%)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(depths)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "accuracy_vs_depth.png"), dpi=200)
        plt.close()

        # Plot 2: Average Confidence vs Depth
        plt.figure(figsize=(7, 4.5))
        plt.plot(depths, depth_stats["top1_confidence"], marker="s", color="#2ca02c", linewidth=2.5)
        plt.title("Average Top-1 Confidence vs. Depth", fontsize=13, fontweight="bold")
        plt.xlabel("ViT Transformer Depth (Number of Blocks)", fontsize=11)
        plt.ylabel("Mean Top-1 Confidence", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(depths)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "confidence_vs_depth.png"), dpi=200)
        plt.close()

        # Plot 3: Average Entropy vs Depth
        plt.figure(figsize=(7, 4.5))
        plt.plot(depths, depth_stats["entropy"], marker="^", color="#d62728", linewidth=2.5)
        plt.title("Average Prediction Entropy vs. Depth", fontsize=13, fontweight="bold")
        plt.xlabel("ViT Transformer Depth (Number of Blocks)", fontsize=11)
        plt.ylabel("Mean Predictive Entropy (nats)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(depths)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "entropy_vs_depth.png"), dpi=200)
        plt.close()

        # Plot 4: Average Margin vs Depth
        plt.figure(figsize=(7, 4.5))
        plt.plot(depths, depth_stats["prediction_margin"], marker="D", color="#9467bd", linewidth=2.5)
        plt.title("Average Prediction Margin vs. Depth", fontsize=13, fontweight="bold")
        plt.xlabel("ViT Transformer Depth (Number of Blocks)", fontsize=11)
        plt.ylabel("Mean Prediction Margin (Top1 - Top2)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(depths)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "margin_vs_depth.png"), dpi=200)
        plt.close()

        # Plot 5: Estimated FLOPs vs Depth
        plt.figure(figsize=(7, 4.5))
        mflops = depth_stats["estimated_flops"] / 1e6
        plt.plot(depths, mflops, marker="v", color="#ff7f0e", linewidth=2.5)
        plt.title("Analytical Computational Cost vs. Depth", fontsize=13, fontweight="bold")
        plt.xlabel("ViT Transformer Depth (Number of Blocks)", fontsize=11)
        plt.ylabel("Analytical Cost (MFLOPs)", fontsize=11)
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.xticks(depths)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "flops_vs_depth.png"), dpi=200)
        plt.close()

        print(f"[Profiles] Diagnostic plots saved to: {output_dir}")

    def generate_summary_report(
        self, df_profiles: pd.DataFrame, df_summary: pd.DataFrame, report_path: str
    ) -> None:
        """Generate human-readable Markdown summary report."""
        num_images = df_summary.shape[0]
        num_classes = df_summary["true_class"].nunique()

        depth_agg = df_profiles.groupby("depth").agg({
            "correct": "mean",
            "top1_confidence": "mean",
            "entropy": "mean",
            "prediction_margin": "mean",
            "agrees_with_final": "mean",
            "estimated_flops": "first",
        }).reset_index()

        md = []
        md.append("# Reference Computational Profiles — Prototype Summary Report\n")
        md.append("## 1. Dataset Overview\n")
        md.append(f"- **Total Images Processed**: {num_images}")
        md.append(f"- **Unique Classes**: {num_classes}")
        md.append(f"- **Images per Class**: {num_images // num_classes}")
        md.append(f"- **Evaluated Depths**: {self.depths}")
        md.append(f"- **Total Profile Observations**: {len(df_profiles)}\n")

        md.append("## 2. Reference Model Specification\n")
        md.append(f"- **Architecture**: {self.model.num_blocks}-Block Vision Transformer (ViT)")
        md.append(f"- **Patch Size**: {self.model.patch_size}x{self.model.patch_size}")
        md.append(f"- **Embedding Dimension**: {self.model.embed_dim}")
        md.append(f"- **Attention Heads**: {self.model.num_heads} (Head Dim: {self.model.embed_dim // self.model.num_heads})")
        md.append(f"- **MLP Hidden Dimension**: {self.model.mlp_dim}")
        md.append(f"- **Total Parameters**: {sum(p.numel() for p in self.model.parameters()):,}\n")

        md.append("## 3. Depth Results\n")
        md.append("| Depth | Accuracy | Avg Confidence | Avg Entropy | Avg Margin | Final Agreement | FLOPs (MFLOPs) |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

        for _, row in depth_agg.iterrows():
            d = int(row["depth"])
            acc = f"{row['correct'] * 100:.2f}%"
            conf = f"{row['top1_confidence']:.3f}"
            ent = f"{row['entropy']:.3f}"
            margin = f"{row['prediction_margin']:.3f}"
            agree = f"{row['agrees_with_final'] * 100:.2f}%"
            mflops = f"{row['estimated_flops'] / 1e6:.2f}"
            md.append(f"| {d} | {acc} | {conf} | {ent} | {margin} | {agree} | {mflops} |")

        md.append("\n## 4. Derived Target Distribution\n")
        correct_req = df_summary["reference_required_depth_correct"].value_counts(dropna=False).to_dict()
        md.append("### Distribution of `reference_required_depth_correct`:")
        for k, v in sorted(correct_req.items(), key=lambda x: str(x[0])):
            label = f"Depth {k}" if pd.notna(k) else "Never Correct"
            md.append(f"- **{label}**: {v} images ({v/num_images*100:.1f}%)")

        agree_req = df_summary["reference_required_depth_final_agreement"].value_counts(dropna=False).to_dict()
        md.append("\n### Distribution of `reference_required_depth_final_agreement`:")
        for k, v in sorted(agree_req.items(), key=lambda x: str(x[0])):
            label = f"Depth {k}" if pd.notna(k) else "Never Agrees"
            md.append(f"- **{label}**: {v} images ({v/num_images*100:.1f}%)")

        md.append("\n---\n*Note: Derived targets are reference measurements for evaluating difficulty estimators; they are not objective ground truth.*")

        with open(report_path, "w", encoding="utf-8") as f:
            f.write("\n".join(md) + "\n")
        print(f"[Profiles] Human-readable summary written to: {report_path}")
