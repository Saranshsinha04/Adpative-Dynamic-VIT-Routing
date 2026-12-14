"""
Generate 6 high-resolution (300 DPI) academic architecture & UML diagrams for the
Technical Report and Software Requirements Specification (SRS).

Scope: Strictly limited to the 7 Google Colab notebooks and Python research pipeline
(CIFAR-10 -> CIFAR-100 -> SKDR-ViT -> PathMNIST-224 & DermaMNIST-224).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join("dynamic_vit_project", "results", "report_diagrams")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#334155"


def _box(ax, x, y, w, h, title, body="", fc="#f8fafc", ec="#1e3a8a", lw=1.5, title_size=9.5, body_size=7.6, title_color="#0f172a"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.06,rounding_size=0.14",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.31, body, ha="center", va="center",
                fontsize=body_size, color="#334155", linespacing=1.25, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, label="", color="#334155", lw=1.5, rad=0.0, lpos=(0, 0)):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=5
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 + lpos[0]
        my = (y1 + y2) / 2 + lpos[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=7.5, fontweight="bold",
                color=color, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88), zorder=6)


def make_fig1_research_progression():
    fig, ax = plt.subplots(figsize=(12.5, 6.2), dpi=300)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    ax.text(6.25, 5.85, "Four-Stage Cross-Notebook Research Architecture & Experimental Progression",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0f172a")
    ax.text(6.25, 5.52, "Unified Dynamic Vision Transformer Pipeline Across 7 Google Colab Notebooks & 4 Datasets (291,152 Profile Observations)",
            ha="center", va="center", fontsize=8.8, color="#475569")

    # Stage 1
    _box(ax, 0.25, 2.75, 2.75, 2.45,
         "Stage 1: CIFAR-10\nProof-of-Concept",
         "NB-1 & NB-2 (32x32, 10 cls)\n10-Block ReferenceViT\n50,000 rows (10k x 5 depths)\nShared Head | D2 Boundary\n5 Single Estimators (N=1,205)\nLearned MLP: 47.55% exact\n60.10% FLOPs | p=5.4e-10",
         fc="#eff6ff", ec="#2563eb", title_color="#1e40af", body_size=7.3)

    # Stage 2
    _box(ax, 3.35, 2.75, 2.75, 2.45,
         "Stage 2: CIFAR-100\nFine-Grained Scaling",
         "NB-3 & NB-4 (224x224, 100 cls)\n12-Block MultiExitViT (timm)\n120,000 rows (20k unseen x 6)\nDedicated Probes [2..10]\n5 Single vs 4 Combined (N=2,642)\nStacked: 30.02% | Safety: 76.65%\nOpen-loop failure diagnosed",
         fc="#f0fdf4", ec="#16a34a", title_color="#166534", body_size=7.3)

    # Stage 3
    _box(ax, 6.45, 2.75, 2.75, 2.45,
         "Stage 3: 3-Pillar\nSKDR-ViT Architecture",
         "NB-5 (224x224, 100 cls)\nP1: Stop-Grad Self-Distill (T=3)\nP2: 522D vs 302D Ablation\nP3: Survival + Speculative Catch\nUnfiltered N=3,000 Test\nD4 Acc +23.49% | Oracle 60%\n302D Lean Winner (BCE 0.4977)",
         fc="#fefce8", ec="#ca8a04", title_color="#854d0e", body_size=7.3)

    # Stage 4
    _box(ax, 9.55, 2.75, 2.70, 2.45,
         "Stage 4: Clinical AI\nSafety Transfer",
         "NB-6: PathMNIST-224 (107k)\n50-Patient External Hospital\n95.72% (+0.91% vs D12) @ 61.4%\nNB-7: DermaMNIST-224 (10k)\n5-Fold OOF Val Calibration\n86.28% @ 58.7% Saved\n2x Deeper on Malignant Lesions",
         fc="#fef2f2", ec="#dc2626", title_color="#991b1b", body_size=7.3)

    _arrow(ax, 3.02, 3.98, 3.33, 3.98, color="#1e3a8a")
    _arrow(ax, 6.12, 3.98, 6.43, 3.98, color="#1e3a8a")
    _arrow(ax, 9.22, 3.98, 9.53, 3.98, color="#1e3a8a")

    # Shared methodological pillars bar at bottom
    _box(ax, 0.25, 0.35, 12.0, 1.95,
         "Shared Methodological Core & Verification Infrastructure (src/, scripts/, audit/)",
         "", fc="#f8fafc", ec="#475569", lw=1.4, title_size=9.5, title_color="#0f172a")
    # Put title near top of bottom box manually
    ax.patches[-1].set_facecolor("#f8fafc")
    ax.texts[-1].set_position((6.25, 2.02))

    pillars = [
        (0.50, "Early Info Boundary\nDepth 2 (18.58%-20.1%)\nZero Future-Block Leakage", "#e0f2fe", "#0284c7"),
        (3.45, "Stabilization Rule d*\nMonotonic Agreement\nFull Failures -> NaN", "#dcfce7", "#15803d"),
        (6.40, "Exact FLOP Accounting\n1 MAC = 2 FLOPs\nRouter & Miss Overhead", "#fef9c3", "#a16207"),
        (9.35, "Forensic Statistics\nSEED=42 | Zero Leakage\nMcNemar, Wilson, Paired-t", "#fee2e2", "#b91c1c"),
    ]
    for px, txt, fc, ec in pillars:
        _box(ax, px, 0.55, 2.65, 1.22, txt, "", fc=fc, ec=ec, lw=1.2, title_size=7.8, title_color="#0f172a")

    for sx in [1.62, 4.72, 7.82, 10.90]:
        _arrow(ax, sx, 2.72, sx, 2.34, color="#64748b", lw=1.1)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig1_research_progression_arch.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2_skdr_architecture():
    fig, ax = plt.subplots(figsize=(12.5, 6.4), dpi=300)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(6.25, 6.08, "SKDR-ViT: Speculative Survival Depth Routing & Zero-Waste Course Correction",
            ha="center", va="center", fontsize=12.8, fontweight="bold", color="#0f172a")
    ax.text(6.25, 5.76, "Self-Distilled 12-Block ViT-Tiny Backbone | Lean (192 + C + 10)D Depth-2 Router | Calibrated Speculative Verification",
            ha="center", va="center", fontsize=8.6, color="#475569")

    # Input & Blocks 1-2
    _box(ax, 0.25, 3.55, 1.85, 1.70,
         "Input Image\n224x224 RGB",
         "16x16 PatchEmbed\n196 Patches + [CLS]\n197 Tokens (D=192)",
         fc="#f1f5f9", ec="#475569", title_size=8.8)

    _box(ax, 2.45, 3.55, 2.25, 1.70,
         "ViT Blocks 1 & 2\n(Mandatory Prefix)",
         "Early Info Boundary d=2\n467.5 MFLOPs (18.58%)\nExit Head 2: LN + Linear\nOutputs: h2 (192D), z2 (C)",
         fc="#eff6ff", ec="#2563eb", title_color="#1e40af", title_size=8.8)

    # Router path (top)
    _box(ax, 5.15, 3.70, 2.55, 1.65,
         "Hybrid Depth-2 Router\n(SurvivalDepthEstimator)",
         "Input x2: 192D [CLS] + C Logits\n+ 10D Unc/Norms (302/211/209D)\nMLP: in -> 256 -> 128 -> 6\nPredicts S(d|x2) = P(corr at d)\nCost: 0.18-0.26 MFLOPs",
         fc="#fefce8", ec="#ca8a04", title_color="#854d0e", title_size=8.5, body_size=7.2)

    # Speculative jump
    _box(ax, 8.15, 3.70, 1.95, 1.65,
         "Speculative Jump\nto Target d1",
         "Select earliest d1:\nS(d1|x2) >= tau\nSkip ALL intermediate\nexit heads [2..d1-2]",
         fc="#f0fdf4", ec="#16a34a", title_color="#166534", title_size=8.6, body_size=7.3)

    # Verification gate
    _box(ax, 10.45, 3.70, 1.80, 1.65,
         "Calibrated Check\nat Depth d1",
         "Logistic Calibrator\n[Conf, Marg, Ent]\nR(d1) >= gamma ?\nCost: 0.003-0.039 MF",
         fc="#faf5ff", ec="#7c3aed", title_color="#5b21b6", title_size=8.5, body_size=7.3)

    # Exit Hit Box
    _box(ax, 10.25, 1.10, 2.00, 1.45,
         "SPECULATION HIT\nImmediate Early Exit",
         "Return Prediction y(d1)\nZero Extra Blocks\nSaves 24%-75% FLOPs",
         fc="#dcfce7", ec="#15803d", title_color="#14532d", title_size=8.6, body_size=7.5)

    # Course Correction Box (Zero-Waste Continuation)
    _box(ax, 5.15, 0.90, 4.45, 1.85,
         "ZERO-WASTE COURSE CORRECTION\n(On Speculation Miss: R(d1) < gamma)",
         "Resume forwarding existing token tensor z(d1) with ZERO discarded blocks:\n"
         "  - Penultimate Mode: jump to d2 = max(d1 + 1 step, D10)\n"
         "  - Adaptive Stride Mode: jump to d2 = min(d1 + 2 steps, D12)\n"
         "Re-verify R(d2) >= gamma -> Exit at d2, else complete to Full D12",
         fc="#fef2f2", ec="#dc2626", title_color="#991b1b", title_size=8.0, body_size=7.1)

    # Self-Distillation Training Annotation Box (bottom left)
    _box(ax, 0.25, 0.90, 4.45, 1.85,
         "Offline Training Pillar 1: Stop-Gradient Self-Distillation",
         "Jointly train all 6 exits [2,4,6,8,10,12] with detached Depth-12 teacher:\n"
         "  L = CE(z12, y) + sum_d w_d * [(1-a)*CE(z_d, y) + a*T^2*KL(p_d^T || sg(p_12^T))]\n"
         "T = 3.0, alpha = 0.5 | Eliminates backbone feature procrastination\n"
         "(CIFAR-100 D4 Acc: 39.47% -> 62.96%, Oracle Savings: 44.8% -> 60.0%)",
         fc="#f0f9ff", ec="#0284c7", title_color="#075985", title_size=8.2, body_size=7.2)

    _arrow(ax, 2.12, 4.40, 2.43, 4.40)
    _arrow(ax, 4.72, 4.48, 5.13, 4.48, label="h2, z2", lpos=(0, 0.25))
    _arrow(ax, 7.72, 4.52, 8.13, 4.52, label="S(d)", lpos=(0, 0.25))
    _arrow(ax, 10.12, 4.52, 10.43, 4.52)
    _arrow(ax, 11.35, 3.68, 11.35, 2.57, label="YES (Hit)", color="#15803d", lpos=(0.55, 0))
    _arrow(ax, 10.45, 3.90, 9.62, 2.35, label="NO (Miss)", color="#dc2626", rad=0.12, lpos=(-0.55, 0.15))

    # Dashed arrow from Self-Distillation box up to Blocks 1-2
    arr_d = FancyArrowPatch((2.45, 2.78), (3.40, 3.52), arrowstyle="-|>,head_length=5,head_width=3",
                            linestyle="--", color="#0284c7", linewidth=1.3, zorder=5)
    ax.add_patch(arr_d)
    ax.text(2.25, 3.15, "Distilled Weights", fontsize=7.3, fontweight="bold", color="#0284c7")

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_skdr_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3_srs_context_dfd():
    fig, ax = plt.subplots(figsize=(12.2, 6.8), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 6.8)
    ax.axis("off")

    ax.text(6.1, 6.48, "Level-1 Data Flow Diagram (DFD): Adaptive Dynamic ViT Research Software System",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#0f172a")
    ax.text(6.1, 6.16, "Data Pipelines, Colab GPU Processes, and Persistent Research Artifacts Across 7 Notebooks",
            ha="center", va="center", fontsize=8.5, color="#475569")

    # External Entities (left)
    _box(ax, 0.25, 4.35, 2.15, 1.35, "External Entity:\nDataset Hubs",
         "Torchvision (CIFAR-10/100)\nHF CDN (PathMNIST-224)\nMedMNIST/Zenodo (Derma)\ntimm Pretrained Weights",
         fc="#e2e8f0", ec="#334155", title_size=8.4, body_size=7.0)
    _box(ax, 0.25, 1.55, 2.15, 1.35, "External Entity:\nML Researcher /\nColab Operator",
         "Hyperparameters (SEED=42)\nAccuracy Budgets (dVal)\nNotebook Execution &\nStatistical Verification",
         fc="#e2e8f0", ec="#334155", title_size=8.4, body_size=7.0)

    # Processes (center)
    _box(ax, 3.15, 4.55, 2.65, 1.25, "P1.0 Backbone Training &\nSelf-Distillation",
         "ReferenceViT / MultiExitViT /\nSKDRViT (FP16 AMP, KD T=3)\nNB-1, NB-3, NB-5, NB-6, NB-7",
         fc="#eff6ff", ec="#2563eb", title_color="#1e40af", title_size=8.3, body_size=7.1)

    _box(ax, 3.15, 2.75, 2.65, 1.25, "P2.0 Multi-Depth Profiler\n& Target Stabilizer",
         "Single-pass sweep [2..10/12]\nFP32 Softmax/Margin/Entropy\nMonotonic Rule d* + NaN filter",
         fc="#f0fdf4", ec="#16a34a", title_color="#166534", title_size=8.3, body_size=7.1)

    _box(ax, 3.15, 0.75, 2.65, 1.40, "P3.0 Estimators & SKDR\nSurvival Router Engine",
         "5 Single + 4 Combined Routers\nSurvivalDepthEstimator (BCE)\nLogistic Calibrator & OOF Tuning\nNB-2, NB-4, NB-5, NB-6, NB-7",
         fc="#fefce8", ec="#ca8a04", title_color="#854d0e", title_size=8.2, body_size=7.1)

    _box(ax, 6.55, 0.75, 2.55, 1.40, "P4.0 Statistical Audit &\nClinical Safety Evaluator",
         "Exact Acc, MAE, Real FLOPs\nMcNemar, Wilson CI, Paired-t\nTumor Recall, Mal. Sens/FNR\naudit/ & scripts/evaluate_*.py",
         fc="#fef2f2", ec="#dc2626", title_color="#991b1b", title_size=8.2, body_size=7.1)

    # Data Stores (right & middle-right)
    _box(ax, 6.55, 4.65, 2.55, 1.05, "D1: Model Checkpoints",
         "reference_vit*.pt\nskdr_distilled_vit_*.pt",
         fc="#f8fafc", ec="#475569", lw=1.3, title_size=8.2, body_size=7.2)

    _box(ax, 6.55, 2.85, 2.55, 1.15, "D2: Profiles & Features",
         "*_computational_profiles.parquet\n*_reference_targets.csv\n*_early_features_depth2.pt",
         fc="#f8fafc", ec="#475569", lw=1.3, title_size=8.2, body_size=7.0)

    _box(ax, 9.60, 2.65, 2.35, 1.45, "D3: Router Bundles",
         "learned_estimator.pt\nskdr_router_bundle_*.pt\n(Weights + Scaler +\nCalibrators + tau/gamma)",
         fc="#f8fafc", ec="#475569", lw=1.3, title_size=8.2, body_size=7.1)

    _box(ax, 9.60, 0.75, 2.35, 1.40, "D4: Audit Reports &\nPublication Plots",
         "*_benchmark_results.csv\n*_statistical_tests.csv\n*_per_tissue/lesion.csv\nPareto & Clinical PNGs",
         fc="#f8fafc", ec="#475569", lw=1.3, title_size=8.2, body_size=7.1)

    # Flows
    _arrow(ax, 2.42, 5.15, 3.13, 5.15, label="Train/Eval", lpos=(0, 0.22))
    _arrow(ax, 2.42, 4.60, 3.13, 3.55, label="Unseen Splits", lpos=(-0.05, 0.24))
    _arrow(ax, 2.42, 2.35, 3.13, 5.00, color="#64748b", lw=1.1, rad=-0.12)
    _arrow(ax, 2.42, 2.00, 3.13, 1.45, label="Configs", lpos=(0, -0.22))
    _arrow(ax, 5.82, 5.18, 6.53, 5.18, label="Weights", lpos=(0, 0.22))
    _arrow(ax, 6.55, 4.90, 5.82, 3.70, label="Load Ckpt", lpos=(0.30, 0.12))
    _arrow(ax, 5.82, 3.40, 6.53, 3.40, label="Parquet/PT", lpos=(0, 0.22))
    _arrow(ax, 6.55, 3.05, 5.82, 1.80, label="D2 Tensors", lpos=(-0.38, 0.14))
    _arrow(ax, 5.82, 1.45, 6.53, 1.45, label="Preds/Costs", lpos=(0, 0.22))
    _arrow(ax, 5.82, 1.85, 9.58, 3.15, label="Serialize", rad=-0.08, lpos=(0.0, 0.25))
    _arrow(ax, 9.12, 1.45, 9.58, 1.45)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_srs_context_dfd.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_actor(ax, x, y, label):
    ax.add_patch(plt.Circle((x, y + 0.34), 0.13, fill=False, ec="#0f172a", lw=1.5, zorder=4))
    ax.plot([x, x], [y + 0.21, y - 0.14], color="#0f172a", lw=1.5, zorder=4)
    ax.plot([x - 0.22, x + 0.22], [y + 0.08, y + 0.08], color="#0f172a", lw=1.5, zorder=4)
    ax.plot([x, x - 0.18], [y - 0.14, y - 0.40], color="#0f172a", lw=1.5, zorder=4)
    ax.plot([x, x + 0.18], [y - 0.14, y - 0.40], color="#0f172a", lw=1.5, zorder=4)
    ax.text(x, y - 0.54, label, ha="center", va="top", fontsize=8.3, fontweight="bold", color="#0f172a")


def make_fig4_srs_use_case():
    fig, ax = plt.subplots(figsize=(10.5, 7.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(5.25, 6.90, "UML Use Case Diagram: Adaptive Dynamic ViT & SKDR-ViT Research System",
            ha="center", va="center", fontsize=12.0, fontweight="bold", color="#0f172a")

    boundary = patches.Rectangle((2.35, 0.35), 5.80, 6.20, fc="#f8fafc", ec="#1e3a8a", lw=1.7, zorder=1)
    ax.add_patch(boundary)
    ax.text(5.25, 6.32, "Colab & Python Dynamic ViT Research Framework (NB-1 .. NB-7)",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1e3a8a")

    _draw_actor(ax, 1.05, 4.90, "ML Researcher /\nExperiment Operator")
    _draw_actor(ax, 1.05, 1.85, "Academic Auditor /\nClinical Evaluator")
    _draw_actor(ax, 9.45, 4.90, "Colab CUDA GPU\n& Drive Storage")
    _draw_actor(ax, 9.45, 1.85, "Dataset & Weight\nRepositories")

    use_cases = [
        ("UC-01: Train / Self-Distill Multi-Exit ViT Backbone", 5.25, 5.65),
        ("UC-02: Profile Multi-Depth Signals & Kinematics", 5.25, 4.78),
        ("UC-03: Derive Stabilized Required Depth (d*) Targets", 5.25, 3.91),
        ("UC-04: Train & Compare Single vs. Combined Estimators", 5.25, 3.04),
        ("UC-05: Calibrate & Execute SKDR Speculative Routing", 5.25, 2.17),
        ("UC-06: Run Statistical & Clinical Safety Audits", 5.25, 1.30),
    ]
    for lbl, cx, cy in use_cases:
        el = patches.Ellipse((cx, cy), 4.95, 0.64, fc="#ffffff", ec="#2563eb", lw=1.4, zorder=3)
        ax.add_patch(el)
        ax.text(cx, cy, lbl, ha="center", va="center", fontsize=8.3, color="#0f172a", zorder=4)

    # Links
    for cy in [5.65, 4.78, 3.91, 3.04, 2.17]:
        ax.plot([1.45, 2.77], [4.90, cy], color="#475569", lw=1.1, zorder=2)
    for cy in [3.91, 2.17, 1.30]:
        ax.plot([1.45, 2.77], [1.85, cy], color="#475569", lw=1.1, zorder=2)
    for cy in [5.65, 4.78, 3.04, 2.17]:
        ax.plot([9.05, 7.73], [4.90, cy], color="#475569", lw=1.1, zorder=2)
    for cy in [5.65, 4.78, 1.30]:
        ax.plot([9.05, 7.73], [1.85, cy], color="#475569", lw=1.1, zorder=2)

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_srs_use_case.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5_srs_class_diagram():
    fig, ax = plt.subplots(figsize=(12.2, 7.8), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 7.8)
    ax.axis("off")

    ax.text(6.1, 7.50, "UML Class & Module Architecture Diagram: Multi-Exit Backbones, Estimators & SKDR Router",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#0f172a")

    def draw_cls(x, y, w, h, name, attrs, methods, hdr_fc="#dbeafe", ec="#1e3a8a"):
        ax.add_patch(patches.Rectangle((x, y), w, h, fc="#ffffff", ec=ec, lw=1.3, zorder=3))
        ax.add_patch(patches.Rectangle((x, y + h - 0.38), w, 0.38, fc=hdr_fc, ec=ec, lw=1.3, zorder=4))
        ax.text(x + w / 2, y + h - 0.19, name, ha="center", va="center", fontsize=8.2, fontweight="bold", color="#0f172a", zorder=5)
        cy = y + h - 0.55
        for a in attrs:
            ax.text(x + 0.08, cy, a, ha="left", va="center", fontsize=6.9, color="#334155", zorder=5)
            cy -= 0.21
        div = cy + 0.08
        ax.plot([x, x + w], [div, div], color=ec, lw=0.9, zorder=5)
        cy = div - 0.16
        for m in methods:
            ax.text(x + 0.08, cy, m, ha="left", va="center", fontsize=6.9, color="#0f172a", zorder=5)
            cy -= 0.21

    # Row 1: Backbones
    draw_cls(0.25, 5.10, 3.60, 2.05, "ReferenceViT (CIFAR-10)",
             ["- blocks: ModuleList[10]", "- embed_dim: int = 192", "- norm, head: Linear(192,10)"],
             ["+ forward_depths(x, depths)", "+ forward_features_to_depth(x, d)", "+ get_flops_for_depth(d): int"])

    draw_cls(4.30, 5.10, 3.60, 2.05, "MultiExitViT (CIFAR-100)",
             ["- backbone: timm vit_tiny_224", "- exit_heads: ModuleDict[2..10]", "- intermediate_depths: List[int]"],
             ["+ extract_intermediate_cls(x)", "+ forward_depths(x, depths)", "+ forward(x): Tensor"])

    draw_cls(8.35, 5.10, 3.60, 2.05, "SKDRMultiExitViT / Medical / Derma",
             ["- backbone: vit_tiny_patch16_224", "- exit_heads: LN+Linear(192, C)", "- center_mask: BoolTensor[196]"],
             ["+ forward_all_exits(x): Dict", "+ _cls_attention_focus_stats()", "+ forward_kinematics_and_depths()"],
             hdr_fc="#dcfce7", ec="#15803d")

    # Row 2: BaseEstimator & Single/Combined Estimators
    draw_cls(0.25, 2.65, 3.60, 1.95, "BaseEstimator (Abstract)",
             ["+ name: str", "+ allowed_depths: List[int]", "+ is_fitted: bool"],
             ["+ fit(X_tr, y_tr, val_data)", "+ predict(X): ndarray", "+ predict_proba(X): ndarray"],
             hdr_fc="#fef9c3", ec="#a16207")

    draw_cls(4.30, 2.65, 3.60, 1.95, "Single Depth-2 Estimators (5)",
             ["- ScalarThreshold (Conf/Ent/Mar)", "- FeatureBasedEstimator (LogReg)", "- LearnedMLPEstimator (DepthMLP)"],
             ["+ fit(X_d2, y_dstar)", "+ predict(X_d2): ndarray", "+ save() / load()"],
             hdr_fc="#fef9c3", ec="#a16207")

    draw_cls(8.35, 2.65, 3.60, 1.95, "Combined Estimators (4)",
             ["- MultiScalarFusion (HistGBDT)", "- HybridFeatureScalarMLP (302D)", "- StackedMetaEnsemble (SLSQP)", "- SafetyConservative (Max)"],
             ["+ build_hybrid_depth2_features()", "+ predict(X_d2): ndarray"],
             hdr_fc="#fef9c3", ec="#a16207")

    # Row 3: SKDR Core
    draw_cls(0.25, 0.25, 3.60, 1.95, "SurvivalDepthEstimator",
             ["- model: _SurvivalNet (in->256->128->6)", "- scaler: StandardScaler", "- in_dim: 302 / 522 / 211 / 209"],
             ["+ fit(X_tr, C_tr, val_data)", "+ predict_survival(X): (N, 6)", "+ analytical_router_mflops()"],
             hdr_fc="#fee2e2", ec="#b91c1c")

    draw_cls(4.30, 0.25, 3.60, 1.95, "DepthReliabilityCalibrator",
             ["- scalers: List[StandardScaler]", "- models: List[LogisticRegression]", "- allowed_depths: [2..12]"],
             ["+ fit(conf, marg, entr, corr)", "+ predict_reliability(): (N, 6)"],
             hdr_fc="#fee2e2", ec="#b91c1c")

    draw_cls(8.35, 0.25, 3.60, 1.95, "SpeculativeDepthRouter",
             ["- flops_arr: ndarray[6]", "- router_mflops, head_mflops", "- fallback: penultimate | stride"],
             ["+ route(surv, rel, tau, gamma)", "+ tune_for_accuracy_budget()"],
             hdr_fc="#fee2e2", ec="#b91c1c")

    # Connectors
    _arrow(ax, 3.87, 6.12, 4.28, 6.12, color="#475569", lw=1.2)
    _arrow(ax, 7.92, 6.12, 8.33, 6.12, color="#475569", lw=1.2)
    _arrow(ax, 4.28, 3.65, 3.87, 3.65, label="inherits", color="#a16207", lw=1.2, lpos=(0, 0.20))
    _arrow(ax, 8.33, 3.65, 7.92, 3.65, label="composes", color="#a16207", lw=1.2, lpos=(0, 0.20))
    _arrow(ax, 1.95, 0.25, 10.15, 0.25, label="S(d|x2)", color="#b91c1c", lw=1.2, rad=0.10, lpos=(0, -0.42))
    _arrow(ax, 7.92, 1.20, 8.33, 1.20, label="R(d)", color="#b91c1c", lw=1.2, lpos=(0, -0.24))
    _arrow(ax, 11.95, 5.10, 11.95, 2.22, label="exit logits & h2", color="#15803d", lw=1.2, rad=-0.06, lpos=(-0.72, 0))

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_srs_class_diagram.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig6_srs_sequence_state():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.6), dpi=300)

    # Left: Sequence Diagram
    ax1.set_xlim(0, 6.4)
    ax1.set_ylim(0, 6.2)
    ax1.axis("off")
    ax1.text(3.2, 5.92, "(a) SKDR-ViT Runtime Inference Sequence", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a")

    lifelines = [("Backbone\n(Blocks 1-12)", 0.9), ("Survival\nRouter (D2)", 2.55), ("Calibrator\nGate", 4.15), ("Output\nLogger", 5.65)]
    for lbl, lx in lifelines:
        _box(ax1, lx - 0.62, 5.05, 1.24, 0.58, lbl, "", fc="#dbeafe", ec="#1e3a8a", lw=1.2, title_size=7.6)
        ax1.plot([lx, lx], [0.45, 5.03], linestyle="--", color="#64748b", lw=1.1, zorder=1)

    msgs = [
        (0.9, 2.55, 4.55, "1. h2, z2 (Blocks 1-2)", "#1e3a8a"),
        (2.55, 0.9, 4.00, "2. Speculate d1 (S>=tau)", "#ca8a04"),
        (0.9, 4.15, 3.45, "3. Forward to d1 -> [Conf,Marg,Ent]", "#16a34a"),
        (4.15, 5.65, 2.85, "4a. [Hit: R(d1)>=gamma] Exit y(d1)", "#15803d"),
        (4.15, 0.9, 2.25, "4b. [Miss] Continue Tokens -> d2", "#dc2626"),
        (0.9, 4.15, 1.65, "5. Re-check R(d2) at fallback", "#7c3aed"),
        (4.15, 5.65, 1.05, "6. Exit y(d2) or Full D12 + FLOPs", "#0f172a"),
    ]
    for x1, x2, y, lbl, col in msgs:
        _arrow(ax1, x1, y, x2, y, label=lbl, color=col, lw=1.3, lpos=(0, 0.21))

    # Right: State Transition Diagram
    ax2.set_xlim(0, 6.2)
    ax2.set_ylim(0, 6.2)
    ax2.axis("off")
    ax2.text(3.1, 5.92, "(b) Token Execution State Machine", ha="center", va="center", fontsize=10.2, fontweight="bold", color="#0f172a")

    ax2.add_patch(plt.Circle((0.75, 5.15), 0.14, fc="#0f172a", ec="#0f172a", zorder=4))
    _box(ax2, 1.45, 4.80, 3.65, 0.72, "S1: Prefix Encoded (Depth 2)", "Compute h2, z2, x2 | 467.5 MFLOPs", fc="#eff6ff", ec="#2563eb", title_size=8.0, body_size=7.0)
    _box(ax2, 1.45, 3.55, 3.65, 0.72, "S2: Speculative Jump (Depth d1)", "Execute Blocks 3..d1 (No mid heads)", fc="#fefce8", ec="#ca8a04", title_size=8.0, body_size=7.0)
    _box(ax2, 0.35, 2.05, 2.45, 0.80, "S3: Fallback Jump (d2)", "Zero-waste continuation\nd2 = d1+2 or max(d1+1,10)", fc="#fef2f2", ec="#dc2626", title_size=7.8, body_size=6.8)
    _box(ax2, 3.40, 2.05, 2.45, 0.80, "S4: Full Depth (D12)", "Execute remaining blocks\nto Depth 12 terminal head", fc="#f1f5f9", ec="#475569", title_size=7.8, body_size=6.8)
    _box(ax2, 1.70, 0.55, 2.80, 0.75, "S5: Terminated / Emitted", "Emit class y_hat & exact MFLOPs", fc="#dcfce7", ec="#15803d", title_size=8.0, body_size=7.0)

    _arrow(ax2, 0.90, 5.15, 1.43, 5.15)
    _arrow(ax2, 3.28, 4.78, 3.28, 4.29, label="S(d1)>=tau", lpos=(0.65, 0))
    _arrow(ax2, 2.25, 3.53, 1.60, 2.88, label="R(d1)<gamma", color="#dc2626", lpos=(-0.55, 0.08))
    _arrow(ax2, 5.10, 3.85, 4.52, 0.92, label="Hit: R>=gamma", color="#15803d", rad=-0.45, lpos=(0.70, 0.10))
    _arrow(ax2, 2.82, 2.45, 3.38, 2.45, label="R(d2)<g", color="#dc2626", lpos=(0, 0.22))
    _arrow(ax2, 1.60, 2.03, 2.45, 1.32, label="R(d2)>=g", color="#15803d", lpos=(-0.48, -0.05))
    _arrow(ax2, 4.55, 2.03, 3.75, 1.32, label="Done", color="#334155", lpos=(0.35, -0.05))

    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig6_srs_sequence_state.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1_research_progression()
    make_fig2_skdr_architecture()
    make_fig3_srs_context_dfd()
    make_fig4_srs_use_case()
    make_fig5_srs_class_diagram()
    make_fig6_srs_sequence_state()
    print(f"Generated 6 diagrams in {OUT_DIR}")
